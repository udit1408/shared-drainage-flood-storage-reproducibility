"""Boundary rivers and urban channels from OSM, burned into the 30 m terrain.

Generic rules:
- Boundary rivers (city config, by name): cells of OSM water polygons that touch the named centrelines, plus WorldCover
  water (class 80 majority) within river_buffer_m of them, plus the centreline cells; closed by one cell. They leave the
  2D domain and become a stage (or tide) boundary on their banks.
- Channels: OSM waterways of the configured types (named only, if set), other than the boundary rivers. Centreline
  cells (all cells the line touches, so the path is edge-connected) or, if the width (OSM tag, else type default)
  exceeds 1.5 cells, the cells of the line buffered by half the width.
- Burn: bed = min(DTM, bank level - depth[type]), bank level = 5 x 5 minimum of the DTM over non-channel cells.
  No downstream-monotonic profile is imposed (OSM way direction is unreliable on flat deltas); the 2D solver passes
  small humps by ponding.
- Gated crossings: within one cell of an OSM dyke/embankment line the channel is not burned (outfall sluices are
  taken as closed at high river stage; pumps are not modelled).
"""

from __future__ import annotations

import numpy as np

from common import Grid, name_match
from terrain import wc_frac


def _raster(geoms, g: Grid, all_touched=True, values=None, dtype=np.uint8):
    from rasterio.features import rasterize

    if not geoms:
        return np.zeros((g.ny, g.nx), dtype)
    shapes = zip(geoms, values) if values is not None else ((x, 1) for x in geoms)
    return rasterize(shapes, out_shape=(g.ny, g.nx), transform=g.transform, all_touched=all_touched, dtype=dtype)


def boundary_rivers(c: dict, g: Grid, osm: dict, wc_counts) -> tuple[np.ndarray, dict]:
    import shapely
    from scipy import ndimage

    b = c["boundary"]
    names, al = b.get("rivers", []), b.get("river_aliases", {})
    lines = [w for w in osm["ways"] if name_match(w["name"] + " " + w["name_local"], names, al) and w["type"] in ("river", "canal", "stream")]
    named_polys = [p for p in osm["polys"] if name_match(p["name"], names, al) and p["water"] in ("river", "riverbank")]
    if not lines:
        return np.zeros((g.ny, g.nx), bool), {"rivers": names, "lines": 0}
    allln = shapely.union_all([w["geom"] for w in lines])
    buf = allln.buffer(b.get("river_buffer_m", 150.0))
    polys = [p["geom"] for p in osm["polys"] if p["geom"].intersects(allln) and p["geom"].area > 5e4]
    polys += [p["geom"] for p in named_polys]
    m = _raster(polys, g, all_touched=False).astype(bool)
    near = _raster([buf], g, all_touched=False).astype(bool)
    water = wc_frac(wc_counts, 80) >= 0.5
    m |= water & near
    m |= _raster([w["geom"] for w in lines], g).astype(bool)
    m = ndimage.binary_closing(m, iterations=1) | m
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    keep = np.flatnonzero(size >= 50)
    keep = keep[keep > 0]
    m = np.isin(lab, keep)
    found = sorted({name_match(w["name"] + " " + w["name_local"], names, al) for w in lines}
                   | {name_match(p["name"], names, al) for p in named_polys})
    return m, {"rivers": names, "found": found, "missing": sorted(set(names) - set(found)), "lines": len(lines),
               "osm_polygons": len(polys), "cells": int(m.sum()), "area_km2": float(m.sum() * g.cell ** 2 / 1e6)}


def channel_lines(c: dict, osm: dict) -> list:
    """OSM channels: named waterways of channel_types, plus unnamed river/stream/canal networks (touching ways merged)
    of at least channel_unnamed_min_km; boundary rivers excluded. (Named-only failed in Surat, where OSM leaves the
    khadis unnamed; unnamed drains and ditches stay out: they are mostly short street drains.)"""
    import shapely

    names = c["boundary"].get("rivers", [])
    al = c["boundary"].get("river_aliases", {})
    named, unnamed = [], []
    for w in osm["ways"]:
        if w["type"] not in c["channel_types"]:
            continue
        if names and name_match(w["name"] + " " + w["name_local"], names, al):
            continue
        if w["name"] or w["name_local"]:
            named.append(w)
        elif w["type"] in c.get("channel_unnamed_types", ["river", "stream", "canal"]):
            unnamed.append(w)
    if c.get("channel_named_only", False) or not unnamed:
        return named
    geoms = [w["geom"] for w in unnamed]
    tree = shapely.STRtree(geoms)
    parent = list(range(len(geoms)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(1.0)):
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[ri] = rj
    root = [find(i) for i in range(len(geoms))]
    length = {}
    for i, r in enumerate(root):
        length[r] = length.get(r, 0.0) + geoms[i].length
    keep = [w for i, w in enumerate(unnamed) if length[root[i]] >= c.get("channel_unnamed_min_km", 1.0) * 1e3]
    return named + keep


def burn(c: dict, g: Grid, z: np.ndarray, lines: list, river: np.ndarray, dyke_mask: np.ndarray, valid: np.ndarray):
    from scipy import ndimage

    depth_by = c["channel_depth_m"]
    width_by = c["channel_width_m"]
    order = sorted(set(w["type"] for w in lines), key=lambda t: depth_by.get(t, 1.0))
    ch = np.zeros((g.ny, g.nx), bool)
    depth = np.zeros((g.ny, g.nx), np.float32)
    ctype = np.zeros((g.ny, g.nx), np.uint8)
    types = {t: i + 1 for i, t in enumerate(sorted(width_by))}
    widths = []
    for t in order:                       # deeper types written last
        geoms = []
        for w in [w for w in lines if w["type"] == t]:
            try:
                wid = float(str(w["width"]).split()[0]) if w["width"] else width_by.get(t, 5.0)
            except ValueError:
                wid = width_by.get(t, 5.0)
            widths.append(wid)
            geoms.append(w["geom"].buffer(wid / 2.0) if wid > 1.5 * g.cell else w["geom"])
        m = _raster(geoms, g).astype(bool) & valid & ~river
        ch |= m
        depth[m] = depth_by.get(t, 1.5)
        ctype[m] = types[t]
    gated = ch & dyke_mask
    ch &= ~dyke_mask
    land = np.where(ch | np.isnan(z) | river, np.inf, z)
    bank = ndimage.minimum_filter(land, size=5)
    bank = np.where(np.isfinite(bank), bank, z)
    zb = z.copy()
    zb[ch] = np.minimum(z[ch], bank[ch] - depth[ch])
    names = sorted({w["name"] or w["name_local"] for w in lines if w["name"] or w["name_local"]})
    by_type = {t: {"lines": sum(1 for w in lines if w["type"] == t),
                   "length_km": round(sum(w["geom"].length for w in lines if w["type"] == t) / 1e3, 1),
                   "cells": int((ctype == types[t])[ch].sum()), "depth_m": depth_by.get(t)} for t in order}
    info = {"named_waterways": len(names), "names": names,
            "unnamed_ways_kept": sum(1 for w in lines if not (w["name"] or w["name_local"])), "by_type": by_type,
            "cells": int(ch.sum()),
            "gated_cells_at_dykes": int(gated.sum()),
            "burn_depth_below_dtm_m_p50_p90": [float(np.percentile((z - zb)[ch], q)) for q in (50, 90)] if ch.any() else [],
            "width_rule": "OSM width tag else type default; one cell unless width > 1.5 cells"}
    return zb, ch, ctype, types, info
