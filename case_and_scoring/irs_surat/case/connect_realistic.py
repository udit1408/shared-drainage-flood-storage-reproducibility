"""Experiment S5 (realistic connection): connect closed depressions to the deepened wetland through existing corridors.

S4 (connect_wetland.py) is the idealised version: one-element-wide channels cut into the 2D terrain, any open land,
no cut limit. Its footprint holds 1,527 people and 183 buildings and cuts reach 9.3 m (cold review 1). S5 keeps the
S4 depression census and replaces the channel rule:

  1. Corridors (per element of the original MIKE mesh):
       road   : OSM highway (motorway..track, links, busway) buffered by a half-width per type (ROAD_HALF_WIDTH_M);
       water  : OSM drain/ditch/stream/canal buffered by WATERWAY_HALF_WIDTH_M, or within BANK_STRIP_M of a reach of
                the case's 1D network (creek bank strip);
       open   : classes 0, 3-5 (wetland, crop, vegetated, bare) with no building footprint touching the element.
     An element may carry a drain if it is road, or water / open without a footprint. Built-up land (class 2), water
     bodies (class 1) and land outside SMC (class -1) are allowed only as road (built-up, water) or water corridor
     (built-up, water). Tide-boundary elements and the wetland itself (except the receiving element) are excluded.
     Graph edges whose centroid segment crosses a 1D reach, an OSM river or an OSM canal are removed (no siphons).
  2. Path: Dijkstra (centroid distance) from the depression's lowest element to a wetland element whose bed is at
     least MIN_DROP_M below the depression bottom, within MAX_PATH_M, through allowed elements only.
  3. Invert: the highest non-increasing profile at least D_MIN_M below ground (running minimum from the inlet,
     flush with the receiving wetland bed). Cut = ground - invert. Open drains: cut <= MAX_CUT_M (3 m). A deeper
     segment is allowed only under a road, as a closed culvert, down to CULVERT_MAX_DEPTH_M; elsewhere the elements
     are blocked and the path is searched again (up to MAX_REROUTE times), else the depression is unreachable.
  4. No building may be displaced: the drain polyline (road nodes snapped to the road centreline) buffered by
     width / 2 + CLEARANCE_M must not touch any MS footprint. Elements where it does are blocked and the path is
     searched again. Displaced buildings are therefore 0 by construction and are re-counted on the final geometry.
  5. Width: the smallest of DRAIN_WIDTHS_M whose Manning capacity (bank-full at the mean cut, capped at 1.5 m depth;
     slope = invert drop / length, at least 1e-4) carries the depression storage in DRAIN_TIME_H; else the widest.
     Each element holds at most its corridor width (roads: half the carriageway, at least 3 m; water 6 m; open
     12 m); depressions are routed in rank order and later drains avoid full elements.
  6. Rank: benefit per cost = storage reached / path length (standalone routing). Designs keep the top 0, 25, 50,
     75, 100 % of the reachable depressions (nested prefixes of the 100 % design).

Representation in the model (FloodAstra+ R1.4+, ADR-0010): each drain is a chain of 1D drain links (open rectangular,
code 2; culverts and road crossings closed rectangular, code 3) with the 2D terrain untouched. One inlet at the
depression's lowest element (orifice width x mouth depth, weir perimeter 3 x width) and one two-way inlet at the
receiving wetland element (outlet; rim = invert, so water leaves the drain there and tailwater backs up). Node storage
= half the plan area of the adjoining links. No other inlets: the drains connect depressions, they do not drain streets.

    python connect_realistic.py                    # layers + designs for deepening 1.0 and 0.5 -> derived/s5/
"""

from __future__ import annotations

import gzip
import heapq
import json
import math
from pathlib import Path

import numpy as np

import connect_wetland as cw

MIN_DROP_M = cw.MIN_DROP_M
MAX_PATH_M = cw.MAX_PATH_M
MAX_CUT_M = 3.0
CULVERT_MAX_DEPTH_M = 6.0
D_MIN_M = 0.3
CLEARANCE_M = 0.5
MAX_REROUTE = 40
DRAIN_WIDTHS_M = (3.0, 4.0, 5.0, 6.0)
DRAIN_TIME_H = 6.0
MANNING_OPEN = 0.015
MANNING_CULVERT = 0.013
CULVERT_MAX_HEIGHT_M = 2.0
ROAD_CROSSING_MAX_M = 40.0          # a run of road elements this short between non-road elements = crossing (culvert)
NODE_MIN_SPACING_M = 8.0
FRACTIONS = (0, 25, 50, 75, 100)
DEEPENINGS = (1.0, 0.5)
ROAD_HALF_WIDTH_M = {"motorway": 15, "trunk": 15, "primary": 12, "secondary": 9, "tertiary": 7, "unclassified": 4,
                     "residential": 4, "living_street": 3, "service": 3, "track": 2.5, "road": 4, "busway": 4,
                     "pedestrian": 3, "motorway_link": 5, "trunk_link": 5, "primary_link": 5, "secondary_link": 5,
                     "tertiary_link": 4}
WATERWAY_HALF_WIDTH_M = {"drain": 3.0, "ditch": 2.0, "stream": 4.0, "canal": 8.0}
BARRIER_WATERWAYS = ("river", "canal")
BANK_STRIP_M = 15.0
CAP_WATER_M, CAP_OPEN_M, CAP_ROAD_MIN_M = 6.0, 12.0, 3.0
OSM_BBOX = (21.02, 72.63, 21.32, 72.96)           # S, W, N, E (mesh extent 21.03-21.31 N, 72.64-72.95 E)
CORRIDOR = {0: "none", 1: "road", 2: "water", 3: "open"}


def _paths():
    import surat_case as sc

    ext = sc.LAB / "irs_surat/derived/external"
    return sc, ext, sc.LAB / "irs_surat/derived/s5"


def fetch_osm(path: Path) -> dict:
    """OSM highway and waterway ways with geometry for OSM_BBOX (Overpass), cached at ``path``."""
    if path.exists():
        return json.loads(path.read_text())
    import urllib.parse
    import urllib.request

    s, w, n, e = OSM_BBOX
    q = (f"[out:json][timeout:240];(way[\"highway\"]({s},{w},{n},{e});way[\"waterway\"]({s},{w},{n},{e}););"
         "out geom tags;")
    req = urllib.request.Request("https://overpass-api.de/api/interpreter",
                                 data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "MIRLab-IITGN-research/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return json.loads(raw)


def osm_lines(osm: dict):
    """UTM 43N LineStrings: roads [(geom, half_width, type)], waterways [(geom, half_width, type)]."""
    import shapely
    from pyproj import Transformer

    to_utm = Transformer.from_crs(4326, 32643, always_xy=True)
    roads, waters = [], []
    for el in osm["elements"]:
        g, t = el.get("geometry"), el.get("tags", {})
        if not g or len(g) < 2:
            continue
        x, y = to_utm.transform([p["lon"] for p in g], [p["lat"] for p in g])
        line = shapely.linestrings(np.column_stack([x, y]))
        if t.get("highway") in ROAD_HALF_WIDTH_M:
            roads.append((line, float(ROAD_HALF_WIDTH_M[t["highway"]]), t["highway"]))
        if "waterway" in t:
            waters.append((line, float(WATERWAY_HALF_WIDTH_M.get(t["waterway"], 0.0)), t["waterway"]))
    return roads, waters


def load_buildings(ext: Path, cache: Path):
    """MS building footprints in UTM 43N (shapely array), cached as a ragged array."""
    import shapely
    from pyproj import Transformer

    if cache.exists():
        z = np.load(cache)
        return shapely.from_ragged_array(shapely.GeometryType.POLYGON, z["coords"], (z["off_ring"], z["off_poly"]))
    to_utm = Transformer.from_crs(4326, 32643, always_xy=True)
    s, w, n, e = OSM_BBOX
    polys = []
    for f in sorted((ext / "ms_buildings").glob("*.csv.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                ring = np.asarray(json.loads(line)["geometry"]["coordinates"][0])
                if not (w <= ring[0, 0] <= e and s <= ring[0, 1] <= n):
                    continue
                x, y = to_utm.transform(ring[:, 0], ring[:, 1])
                polys.append(shapely.polygons(np.column_stack([x, y])))
    polys = shapely.make_valid(np.array(polys))
    polys = np.array([p if p.geom_type == "Polygon" else max(getattr(p, "geoms", [p]), key=lambda q: q.area)
                      for p in polys])
    polys = np.array([p for p in polys if p.geom_type == "Polygon" and p.area > 0])
    _, coords, (off_ring, off_poly) = shapely.to_ragged_array(polys)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, coords=coords, off_ring=off_ring, off_poly=off_poly)
    return polys


def reach_lines(sc) -> list:
    """1D network reaches (S3 grid points) as UTM LineStrings."""
    import pandas as pd
    import shapely

    gp = pd.read_csv(sc.EXP / "network_S3/gridpoints.csv")
    group = np.cumsum(gp["index"].to_numpy() == 0) - 1
    return [shapely.linestrings(g[["x", "y"]].to_numpy()) for _, g in gp.groupby(group) if len(g) >= 2]


def build_layers(mesh, classes, out: Path, verbose=True) -> dict:
    """Per-element corridor layers on the original mesh (cached in out): road half-width available for drains,
    water corridor, building contact, crossing-forbidden graph edges."""
    import shapely

    sc, ext, _ = _paths()
    cache = out / "layers_cache.npz"
    if cache.exists():
        return dict(np.load(cache))
    tris = mesh.triangles
    p = mesh.nodes_xy[tris]
    smc = classes >= 0
    tri_geom = np.empty(len(tris), dtype=object)
    tri_geom[smc] = shapely.polygons(np.concatenate([p[smc], p[smc][:, :1]], axis=1))
    idx = np.flatnonzero(smc)
    tg = tri_geom[smc]
    osm = fetch_osm(ext / "osm/surat_roads_waterways_raw.json")
    roads, waters = osm_lines(osm)
    if verbose:
        print(f"OSM: {len(roads)} road ways, {len(waters)} waterways; mesh {len(tris)} elements, SMC {smc.sum()}", flush=True)
    road_w = np.zeros(len(tris))
    rbuf = shapely.buffer(np.array([r[0] for r in roads]), np.array([r[1] for r in roads]), cap_style="flat")
    rhw = np.array([r[1] for r in roads])
    ti, ri = shapely.STRtree(rbuf).query(tg, predicate="intersects")
    np.maximum.at(road_w, idx[ti], 2.0 * rhw[ri])                     # carriageway width of the widest road
    water = np.zeros(len(tris), dtype=bool)
    minor = [w for w in waters if w[1] > 0]
    wbuf = shapely.buffer(np.array([w[0] for w in minor]), np.array([w[1] for w in minor]), cap_style="flat")
    ti, _ = shapely.STRtree(wbuf).query(tg, predicate="intersects")
    water[idx[ti]] = True
    reaches = reach_lines(sc)
    ti, _ = shapely.STRtree(shapely.buffer(np.array(reaches), BANK_STRIP_M)).query(tg, predicate="intersects")
    bank1d = np.zeros(len(tris), dtype=bool)
    bank1d[idx[ti]] = True
    polys = load_buildings(ext, out / "buildings_utm.npz")
    ti, _ = shapely.STRtree(polys).query(tg, predicate="intersects")
    bld = np.zeros(len(tris), dtype=bool)
    bld[idx[ti]] = True
    # forbidden edges: centroid segment crossing a 1D reach, an OSM river or an OSM canal
    indptr, nbr = cw.element_adjacency(mesh.nodes_xy, tris)
    cent = p.mean(axis=1)
    barriers = np.array(reaches + [w[0] for w in waters if w[2] in BARRIER_WATERWAYS])
    src = np.repeat(np.arange(len(tris)), np.diff(indptr))
    und = (src < nbr) & smc[src] & smc[nbr]
    near = np.zeros(len(tris), dtype=bool)
    ti, _ = shapely.STRtree(shapely.buffer(barriers, 60.0)).query(shapely.points(cent[smc]), predicate="intersects")
    near[idx[ti]] = True
    cand = np.flatnonzero(und & near[src] & near[nbr])
    segs = shapely.linestrings(np.stack([cent[src[cand]], cent[nbr[cand]]], axis=1))
    si, _ = shapely.STRtree(barriers).query(segs, predicate="intersects")
    bad = cand[np.unique(si)]
    bad_pairs = np.stack([src[bad], nbr[bad]], axis=1)
    lay = {"road_w": road_w, "water": water | bank1d, "water_osm": water, "bank1d": bank1d, "bld": bld,
           "bad_pairs": bad_pairs, "indptr": indptr, "nbr": nbr}
    np.savez_compressed(cache, **lay)
    return lay


def layer_stats(lay, classes, area) -> dict:
    smc = classes >= 0
    road = lay["road_w"] > 0
    open_ = np.isin(classes, (0, 3, 4, 5)) & ~lay["bld"]
    km2 = lambda m: float(area[m & smc].sum() / 1e6)  # noqa: E731
    return {"smc_elements": int(smc.sum()), "smc_km2": km2(smc),
            "road_elements": int((road & smc).sum()), "road_km2": km2(road),
            "water_elements": int((lay["water"] & smc).sum()), "water_km2": km2(lay["water"]),
            "water_osm_km2": km2(lay["water_osm"]), "bank1d_km2": km2(lay["bank1d"]),
            "open_unbuilt_km2": km2(open_), "building_contact_elements": int((lay["bld"] & smc).sum()),
            "building_contact_km2": km2(lay["bld"]),
            "builtup_class2_km2": km2(classes == 2), "builtup_on_road_km2": km2((classes == 2) & road),
            "crossing_forbidden_edges": int(len(lay["bad_pairs"]))}


def _dijkstra(start, targets, allowed, elen, ip, nb, max_len, edge_bad):
    dist, prev, heap = {start: 0.0}, {}, [(0.0, start)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist.get(i, math.inf):
            continue
        if targets[i] and i != start:
            path = [i]
            while path[-1] != start:
                path.append(prev[path[-1]])
            return path[::-1], d
        if d > max_len:
            return None, d
        for q in range(ip[i], ip[i + 1]):
            j = nb[q]
            if not (allowed[j] or targets[j]) or q in edge_bad:
                continue
            nd = d + elen[q]
            if nd < dist.get(j, math.inf):
                dist[j], prev[j] = nd, i
                heapq.heappush(heap, (nd, j))
    return None, math.inf


def profile(ground, z_end):
    """Highest non-increasing invert >= D_MIN below ground (flush with the receiving bed at the last element)."""
    upper = ground - D_MIN_M
    upper[-1] = min(upper[-1] + D_MIN_M, z_end)
    inv = np.minimum.accumulate(upper)
    return inv, ground - inv


def merge_nodes(pts):
    """Indices of the path points kept as drain nodes (consecutive nodes at least NODE_MIN_SPACING_M apart)."""
    keep = [0]
    for k in range(1, len(pts)):
        if k == len(pts) - 1 or np.hypot(*(pts[k] - pts[keep[-1]])) >= NODE_MIN_SPACING_M:
            keep.append(k)
    if len(keep) >= 3 and np.hypot(*(pts[keep[-1]] - pts[keep[-2]])) < NODE_MIN_SPACING_M:
        keep.pop(-2)
    return np.array(keep)


class Router:
    def __init__(self, mesh, z, classes, lay, w_mask, tide_cells):
        import shapely

        tris = mesh.triangles
        p = mesh.nodes_xy[tris]
        self.cent = p.mean(axis=1)
        self.area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                                 - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        self.bed = z[tris].mean(axis=1)
        self.W = w_mask
        self.classes = classes
        self.road = lay["road_w"] > 0
        tide = np.zeros(len(tris), dtype=bool)
        tide[tide_cells] = True
        smc = classes >= 0
        open_ = np.isin(classes, (0, 3, 4, 5)) & ~lay["bld"]
        self.allowed0 = smc & ~tide & ~w_mask & (self.road | (lay["water"] & ~lay["bld"]) | open_)
        self.ctype = np.where(self.road, 1, np.where(lay["water"], 2, np.where(open_, 3, 0))).astype(np.int8)
        self.cap = np.where(self.road, np.maximum(0.5 * lay["road_w"], CAP_ROAD_MIN_M),
                            np.where(lay["water"], CAP_WATER_M, CAP_OPEN_M))
        self.used = np.zeros(len(tris))
        ip, nb = lay["indptr"], lay["nbr"]
        self.ip, self.nb = ip.tolist(), nb.tolist()
        src = np.repeat(np.arange(len(tris)), np.diff(ip))
        self.elen = np.hypot(*(self.cent[src] - self.cent[nb]).T).tolist()
        bp = {(int(a), int(b)) for a, b in lay["bad_pairs"]}
        bp |= {(b, a) for a, b in bp}
        self.edge_bad = {q for q in np.flatnonzero(np.isin(src, lay["bad_pairs"].ravel())).tolist()
                         if (int(src[q]), self.nb[q]) in bp}
        osm = fetch_osm(_paths()[1] / "osm/surat_roads_waterways_raw.json")
        roads, _ = osm_lines(osm)
        self.road_lines = np.array([r[0] for r in roads])
        self.road_tree = shapely.STRtree(self.road_lines)
        self.bpolys = load_buildings(_paths()[1], _paths()[2] / "buildings_utm.npz")
        self.btree = shapely.STRtree(self.bpolys)

    def points(self, path):
        """Node points: road elements snapped to the nearest road centreline, others at the centroid."""
        import shapely

        pts = self.cent[path].copy()
        r = np.array([self.road[e] for e in path])
        if r.any():
            g = shapely.points(pts[r])
            k = self.road_tree.query_nearest(g, all_matches=False)[1]
            snapped = shapely.get_coordinates(shapely.shortest_line(g, self.road_lines[k]))[1::2]
            pts[r] = snapped
        return pts

    def route(self, s, z_low, width, use_capacity, max_path=MAX_PATH_M):
        """Path, profile and geometry for one depression (lowest element s, bottom z_low); None + reason if none."""
        import shapely

        lim_open = z_low - D_MIN_M + MAX_CUT_M
        lim_culv = z_low - D_MIN_M + CULVERT_MAX_DEPTH_M
        ok = self.allowed0 & ((self.bed <= lim_open) | (self.road & (self.bed <= lim_culv)))
        if use_capacity:
            ok &= self.cap - self.used >= width - 1e-9
        targets = (self.W & (self.bed < z_low - MIN_DROP_M)).tolist()
        allowed = ok.tolist()
        allowed[s] = True
        reason = "no_corridor_path"
        for _ in range(MAX_REROUTE):
            path, L = _dijkstra(s, targets, allowed, self.elen, self.ip, self.nb, max_path, self.edge_bad)
            if path is None:
                return None, reason
            g = self.bed[path].copy()
            inv, cut = profile(g, float(self.bed[path[-1]]))
            deep = (cut > MAX_CUT_M + 1e-9) & ~self.road[path]
            deep |= cut > CULVERT_MAX_DEPTH_M + 1e-9
            if deep.any():
                for e in np.asarray(path)[deep]:
                    allowed[e] = False
                reason = "cut_limit"
                continue
            pts = self.points(path)
            keep = merge_nodes(pts)                       # the building check runs on the final link geometry
            kp = pts[keep]
            line = shapely.linestrings(kp)
            hit = self.btree.query(shapely.buffer(line, 0.5 * width + CLEARANCE_M, cap_style="flat"),
                                   predicate="intersects")
            if hit.size:
                blk = self.btree.geometries[hit]
                segs = shapely.linestrings(np.stack([kp[:-1], kp[1:]], axis=1))
                _, si = shapely.STRtree(shapely.buffer(segs, 0.5 * width + CLEARANCE_M, cap_style="flat")).query(
                    blk, predicate="intersects")
                bad = {path[k] for i in np.unique(si) for k in range(keep[i], keep[i + 1] + 1) if 0 < k < len(path) - 1}
                bad = bad or set(path[1:-1])
                for e in bad:
                    allowed[e] = False
                reason = "building_conflict"
                continue
            return {"path": path, "pts": pts, "keep": keep, "inv": inv, "cut": cut, "ground": g}, None
        return None, reason


def drain_geometry(r, width, router):
    """Nodes (merged at NODE_MIN_SPACING_M) and links of one drain; per-link code, height, corridor type."""
    path, pts, inv, cut, keep = r["path"], r["pts"], r["inv"], r["cut"], r["keep"]
    road = router.road[np.asarray(path)]
    # road crossings: short runs of road elements between non-road elements
    crossing = np.zeros(len(path), dtype=bool)
    k = 0
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    while k < len(path):
        if road[k]:
            j = k
            while j + 1 < len(path) and road[j + 1]:
                j += 1
            if k > 0 and j < len(path) - 1 and seg[j] - seg[k] <= ROAD_CROSSING_MAX_M:
                crossing[k:j + 1] = True
            k = j + 1
        else:
            k += 1
    links = []
    for a, b in zip(keep[:-1], keep[1:]):
        L = max(float(np.hypot(*(pts[b] - pts[a]))), 1.0)                # chord between kept nodes
        mid = slice(a, b + 1)
        c = float(np.min(cut[[a, b]]))
        culvert = bool((cut[mid] > MAX_CUT_M + 1e-9).any() or crossing[mid][1:].any())
        h = float(np.clip(c - 0.3, D_MIN_M, CULVERT_MAX_HEIGHT_M)) if culvert else float(min(max(c, D_MIN_M), MAX_CUT_M))
        ctype = int(router.ctype[path[b]]) if b < len(path) - 1 else int(router.ctype[path[a]])
        links.append({"a": int(a), "b": int(b), "length_m": L, "code": 3 if culvert else 2, "height_m": h,
                      "z_from": float(inv[a]), "z_to": float(inv[b]), "corridor": ctype,
                      "mean_cut_m": float(np.mean(cut[mid])), "culvert": culvert})
    return keep, links


def choose_width(storage_m3, r, length_m):
    slope = max((r["inv"][0] - r["inv"][-1]) / max(length_m, 1.0), 1e-4)
    y = float(min(max(np.mean(r["cut"]), D_MIN_M), 1.5))
    q_need = storage_m3 / (DRAIN_TIME_H * 3600.0)
    for w in DRAIN_WIDTHS_M:
        a, p = w * y, w + 2 * y
        if a * (a / p) ** (2 / 3) * slope ** 0.5 / MANNING_OPEN >= q_need:
            return w, q_need
    return DRAIN_WIDTHS_M[-1], q_need


def candidates(mesh, z, classes, bank_cells, tide_cells, crest, w_nodes):
    """S4 census (same flood fill, thresholds and outlets) on terrain z: candidate depressions."""
    tris = mesh.triangles
    p = mesh.nodes_xy[tris]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    cent = p.mean(axis=1)
    import shapely

    indptr, nbr = cw.element_adjacency(mesh.nodes_xy, tris)
    bed = z[tris].mean(axis=1)
    W = w_nodes[tris].all(axis=1)
    seeds = np.concatenate([np.flatnonzero(W), bank_cells, tide_cells])
    lvl = np.concatenate([bed[W], np.maximum(crest, bed[bank_cells]), bed[tide_cells]])
    lab = np.concatenate([np.full(W.sum(), 1), np.full(len(bank_cells), 2), np.full(len(tide_cells), 3)])
    seed_mask = np.zeros(len(tris), dtype=bool)
    seed_mask[seeds] = True
    fill, label = cw.priority_flood(bed, indptr, nbr, seeds, lvl, lab)
    comp, ncomp = cw.depressions(bed, fill, seed_mask, indptr, nbr, area)
    m = comp >= 0
    c = comp[m]
    depth = (fill - bed)[m]
    vol = np.bincount(c, weights=area[m] * depth, minlength=ncomp)
    dmax = np.zeros(ncomp)
    np.maximum.at(dmax, c, depth)
    ar = np.bincount(c, weights=area[m], minlength=ncomp)
    ar_nd = np.bincount(c, weights=area[m] * np.isin(classes[m], cw.NONDES), minlength=ncomp)
    order = np.lexsort((bed[m], c))
    first = np.r_[True, c[order][1:] != c[order][:-1]]
    low = np.flatnonzero(m)[order[first]]
    tree = shapely.STRtree(shapely.points(cent[W]))
    _, dist_w = tree.query_nearest(shapely.points(cent[m]), return_distance=True, all_matches=False)
    dmin = np.full(ncomp, np.inf)
    np.minimum.at(dmin, c, dist_w)
    cand = (dmax >= cw.MIN_DEPTH_M) & (vol >= cw.MIN_VOLUME_M3) & (ar_nd >= 0.5 * ar) \
        & np.isin(classes[low], cw.NONDES) & (dmin <= cw.RADIUS_M)
    return {"W": W, "comp": comp, "vol": vol, "dmax": dmax, "low": low, "outlet": label[low], "dmin": dmin,
            "cand": cand, "bed": bed, "area": area, "seeds": seeds, "seed_lvl": lvl, "seed_lab": lab,
            "indptr": indptr, "nbr": nbr}


def connected_storage(cs, inlets, inlet_level):
    """Storage of each depression that drains to its inlet: refill with the inlets as extra outlets (S4 check)."""
    seeds = np.concatenate([cs["seeds"], inlets])
    lvl = np.concatenate([cs["seed_lvl"], np.maximum(inlet_level, cs["bed"][inlets])])
    lab = np.concatenate([cs["seed_lab"], np.full(len(inlets), 1)])
    fill2, _ = cw.priority_flood(cs["bed"], cs["indptr"], cs["nbr"], seeds, lvl, lab)
    return np.maximum(fill2 - cs["bed"], 0.0) * cs["area"]


def design_layer(d, mesh, base, classes, lay, coupling, verbose=True):
    """All S5 drains on the terrain with wetland deepening d. Returns (plans in rank order, census, router)."""
    sc, ext, out = _paths()
    bank_cells, crest, tide_cells, w_nodes = coupling
    z = base.node_z + d * (mesh.node_z - base.node_z)
    cs = candidates(mesh, z, classes, bank_cells, tide_cells, crest, w_nodes)
    router = Router(mesh, z, classes, lay, cs["W"], tide_cells)
    ks = np.flatnonzero(cs["cand"])
    skipped = {"no_corridor_path": 0, "cut_limit": 0, "building_conflict": 0}
    plans = []
    for k in ks:                                                # pass A: standalone routes, for the ranking
        s = int(cs["low"][k])
        z_low = float(cs["bed"][s])
        r, why = router.route(s, z_low, DRAIN_WIDTHS_M[0], use_capacity=False)
        if r is None:
            skipped[why] += 1
            continue
        L = float(np.sum(np.hypot(*np.diff(r["pts"][r["keep"]], axis=0).T)))
        plans.append({"k": int(k), "s": s, "z_low": z_low, "L": L, "r0": r})
    if verbose:
        print(f"d={d}: {int(cs['cand'].sum())} candidates, {len(plans)} reachable, skipped {skipped}", flush=True)
    # standalone connected storage (sub-pits excluded), for the ranking
    resid = connected_storage(cs, np.array([p["s"] for p in plans], dtype=np.int64),
                              np.array([p["z_low"] - D_MIN_M for p in plans]))
    for p in plans:
        cells = cs["comp"] == p["k"]
        p["storage_m3"] = float(cs["vol"][p["k"]])
        p["reached_m3"] = float(cs["vol"][p["k"]] - resid[cells].sum())
        p["benefit_per_m"] = p["reached_m3"] / max(p["L"], 1.0)
    plans.sort(key=lambda p: -p["benefit_per_m"])
    built, cap_skip = [], 0
    for rank, p in enumerate(plans):                            # pass B: rank order with corridor capacity
        w, q = choose_width(p["reached_m3"], p["r0"], p["L"])
        r, why = router.route(p["s"], p["z_low"], w, use_capacity=True)
        while r is None and w > DRAIN_WIDTHS_M[0]:
            w -= 1.0
            r, why = router.route(p["s"], p["z_low"], w, use_capacity=True)
        if r is None:
            cap_skip += 1
            continue
        keep, links = drain_geometry(r, w, router)
        router.used[np.asarray(r["path"][:-1])] += w
        built.append({**p, "rank": rank, "width_m": w, "q_design_m3ps": q, "route": r, "keep": keep, "links": links})
    return built, {"candidates": int(cs["cand"].sum()), "candidate_storage_m3": float(cs["vol"][cs["cand"]].sum()),
                   "reachable_standalone": len(plans), "skipped": skipped, "capacity_skipped": cap_skip}, cs, router


def summarise(built, cs, router, people, bcount, label):
    """Per-design report: storage, lengths by corridor, volumes, displacement (buildings, people)."""
    import shapely

    if not built:
        return {"design": label, "drains": 0, "connected_storage_m3": 0.0, "reached_storage_m3": 0.0,
                "length_km": 0.0, "length_by_corridor_km": {}, "open_excavation_m3": 0.0, "culvert_volume_m3": 0.0,
                "displaced_buildings": 0, "displaced_people": 0, "ghs_people_on_footprint": 0.0}
    resid = connected_storage(cs, np.array([b["s"] for b in built], dtype=np.int64),
                              np.array([b["z_low"] - D_MIN_M for b in built]))
    reached = 0.0
    for b in built:
        cells = cs["comp"] == b["k"]
        b["reached_in_design_m3"] = float(cs["vol"][b["k"]] - resid[cells].sum())
        reached += b["reached_in_design_m3"]
    by = {"road": 0.0, "water": 0.0, "open": 0.0, "none": 0.0}
    vol_open = vol_culv = L_culv = 0.0
    fps, foot_people = [], 0.0
    elems = {}
    for b in built:
        w = b["width_m"]
        for lk in b["links"]:
            by[CORRIDOR[lk["corridor"]]] += lk["length_m"]
            if lk["culvert"]:
                vol_culv += lk["length_m"] * w * lk["height_m"]
                L_culv += lk["length_m"]
            else:
                vol_open += lk["length_m"] * w * lk["mean_cut_m"]
        pts = b["route"]["pts"]
        fps.append(shapely.buffer(shapely.linestrings(pts[b["keep"]]), 0.5 * w, cap_style="flat"))
        seg = np.hypot(*np.diff(pts, axis=0).T)
        half = np.r_[0.5 * seg, 0.0] + np.r_[0.0, 0.5 * seg]
        for e, h in zip(b["route"]["path"], half):
            elems[e] = elems.get(e, 0.0) + w * h
    for e, a in elems.items():
        foot_people += people[e] * min(a / router.area[e], 1.0)
    fp = shapely.union_all(np.array(fps))
    hit = router.btree.query(fp, predicate="intersects")
    e = np.array(list(elems))
    return {"design": label, "drains": len(built),
            "storage_of_connected_depressions_m3": float(sum(b["storage_m3"] for b in built)),
            "reached_storage_m3": reached,
            "length_km": float(sum(by.values()) / 1e3),
            "length_by_corridor_km": {k: v / 1e3 for k, v in by.items() if v > 0},
            "footprint_union_km2": float(fp.area / 1e6),
            "culvert_length_km": L_culv / 1e3,
            "open_excavation_m3": vol_open, "culvert_volume_m3": vol_culv,
            "max_cut_m": float(max(b["route"]["cut"].max() for b in built)),
            "max_open_cut_m": float(max((lk["mean_cut_m"] for b in built for lk in b["links"] if not lk["culvert"]), default=0.0)),
            "widths_m": {str(w): int(sum(b["width_m"] == w for b in built)) for w in DRAIN_WIDTHS_M},
            "displaced_buildings": int(hit.size), "displaced_people": 0 if hit.size == 0 else None,
            "ghs_people_on_footprint": float(foot_people),
            "path_elements_by_class": {str(c): int((router.classes[e] == c).sum()) for c in (-1, 0, 1, 2, 3, 4, 5)
                                       if (router.classes[e] == c).any()},
            "ms_bcount_centroid_in_path_elements": float(bcount[e].sum())}


def network_arrays(built, d, label) -> dict:
    """Drain network tables on ORIGINAL mesh elements (mapped to solver cells in drain_spec)."""
    node_elem, node_inv, node_x, node_y, is_in, is_out, drain_of = [], [], [], [], [], [], []
    lf, lt, ll, ln, lc, lw, lh, lzf, lzt = ([] for _ in range(9))
    in_area, in_perim = [], []
    for j, b in enumerate(built):
        path, pts, inv, keep = b["route"]["path"], b["route"]["pts"], b["route"]["inv"], b["keep"]
        off = len(node_elem)
        for n_, k in enumerate(keep):
            node_elem.append(path[k]); node_inv.append(inv[k]); node_x.append(pts[k][0]); node_y.append(pts[k][1])
            is_in.append(n_ == 0 or n_ == len(keep) - 1); is_out.append(n_ == len(keep) - 1); drain_of.append(j)
        for n_, lk in enumerate(b["links"]):
            lf.append(off + n_); lt.append(off + n_ + 1); ll.append(lk["length_m"])
            ln.append(MANNING_CULVERT if lk["culvert"] else MANNING_OPEN); lc.append(lk["code"])
            lw.append(b["width_m"]); lh.append(lk["height_m"]); lzf.append(lk["z_from"]); lzt.append(lk["z_to"])
        h_in, h_out = b["links"][0]["height_m"], b["links"][-1]["height_m"]
        in_area += [b["width_m"] * min(max(h_in, D_MIN_M), 1.0), b["width_m"] * min(max(h_out, 0.5), 1.0)]
        in_perim += [3.0 * b["width_m"], 3.0 * b["width_m"]]
    f, i = (lambda v: np.asarray(v, dtype=np.float64)), (lambda v: np.asarray(v, dtype=np.int64))
    return {"deepening_m": np.float64(d), "label": np.str_(label), "node_elem": i(node_elem),
            "node_invert_m": f(node_inv), "node_x_m": f(node_x), "node_y_m": f(node_y),
            "node_has_inlet": np.asarray(is_in, bool), "node_is_receiver": np.asarray(is_out, bool),
            "node_drain": i(drain_of), "link_from": i(lf), "link_to": i(lt), "link_length_m": f(ll),
            "link_manning_n": f(ln), "link_geometry_code": i(lc), "link_rect_width_m": f(lw),
            "link_rect_height_m": f(lh), "link_from_invert_m": f(lzf), "link_to_invert_m": f(lzt),
            "inlet_orifice_area_m2": f(in_area), "inlet_weir_perimeter_m": f(in_perim)}


def drain_spec(case, design_path: str):
    """DrainNetworkSpec for the solver mesh of ``case`` from a design .npz (run_case.py --connect-realistic)."""
    from floodastra.physics.drain_network import DrainNetworkSpec

    import surat_case as sc

    z = dict(np.load(design_path))
    d_case = 1.0 if sc.WETLAND_DEEPENING_M is None else float(sc.WETLAND_DEEPENING_M)
    if abs(float(z["deepening_m"]) - d_case) > 1e-9:
        raise ValueError(f"design {design_path} is for wetland deepening {float(z['deepening_m'])} m, "
                         f"the case uses {d_case} m (--wetland-depth)")
    cell = np.asarray(case.element_map)[z["node_elem"]]
    if (cell < 0).any():
        raise ValueError("a drain node maps to no solver cell")
    bed = np.asarray(case.topology_host.bed_elevation_m, dtype=np.float64)[cell]
    inv = z["node_invert_m"]
    rim = np.where(z["node_is_receiver"], inv, np.maximum(bed, inv + D_MIN_M))   # receiver: water leaves at once
    inlet = np.flatnonzero(z["node_has_inlet"])
    return DrainNetworkSpec(
        node_invert_m=inv, node_rim_m=rim, node_storage_area_m2=np.zeros(len(inv)), node_cell=cell,
        link_from=z["link_from"], link_to=z["link_to"], link_length_m=z["link_length_m"],
        link_manning_n=z["link_manning_n"], link_geometry_code=z["link_geometry_code"],
        link_rect_width_m=z["link_rect_width_m"], link_rect_height_m=z["link_rect_height_m"],
        link_from_invert_m=z["link_from_invert_m"], link_to_invert_m=z["link_to_invert_m"],
        inlet_node=inlet, inlet_cell=cell[inlet], inlet_orifice_area_m2=z["inlet_orifice_area_m2"],
        inlet_weir_perimeter_m=z["inlet_weir_perimeter_m"], link_storage_to_nodes=True,
        min_node_storage_area_m2=1.0)


def mass_report(system, surface, net, arr, case, v0: dict, backend: str) -> dict:
    """Coupled closure with the drain network: storage change against the ledger's sources and boundary terms."""
    from floodastra.physics import network1d as n1

    def host(x):
        if backend == "cupy":
            import cupy as cp

            return cp.asnumpy(x)
        return np.array(x)

    lg = system.ledger
    vs = float((host(surface.h_m).astype(np.float64) * case.cell_area).sum())
    v1 = float(host(net.volume_m3).astype(np.float64).sum())
    vd = float(lg.get("drain_storage_m3", 0.0))
    inflow = (lg["sources_m3"] + lg["network_inflow_m3"] + lg["surface_boundary_net_m3"]
              + lg["network_boundary_in_m3"] - lg.get("drain_outfall_m3", 0.0) - lg.get("infiltration_m3", 0.0))
    change = (vs - v0["surface"]) + (v1 - v0["network"]) + (vd - lg.get("drain_initial_storage_m3", 0.0))
    return {"surface_m3": [v0["surface"], vs], "network_m3": [v0["network"], v1], "drain_storage_m3": vd,
            "storage_change_m3": change, "ledger_in_m3": inflow, "residual_m3": change - inflow,
            "residual_rel_to_sources": (change - inflow) / max(lg["sources_m3"], 1.0),
            "drain_ledger_m3": {k: v for k, v in lg.items() if k.startswith("drain_")}}


def main() -> None:
    import argparse

    import surat_case as sc
    from floodastra.core.triangular_backend import _orient_triangles_ccw
    from floodastra.io.mike_mesh import read_mike_mesh
    from floodastra.mesh.edges import build_edges

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_paths()[2]))
    ap.add_argument("--deepenings", default=",".join(str(d) for d in DEEPENINGS))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "designs").mkdir(parents=True, exist_ok=True)
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    base = read_mike_mesh(sc.BDIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    classes = np.load(sc.EXP / "replication_index/element_classes.npy").astype(np.int64)
    w_nodes = (base.node_z - mesh.node_z) > 0.01
    oriented, _ = _orient_triangles_ccw(mesh.nodes_xy, mesh.triangles)
    _, right, _, _, _, _, edge_nodes = build_edges(mesh.nodes_xy, oriented)
    _, bank_cells, crest, _ = sc.build_coupling("S3", mesh, oriented, edge_nodes, right, None,
                                                mesh.node_z[mesh.triangles].mean(axis=1), defer_nodes=True)
    tide_cells = np.flatnonzero((mesh.node_code[mesh.triangles] == 2).any(axis=1))
    lay = build_layers(mesh, classes, out)
    ex = np.load(sc.LAB / "irs_surat/derived/external/exposure_by_element.npz")
    p = mesh.nodes_xy[mesh.triangles]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    s4 = json.loads((sc.LAB / "irs_surat/derived/s4_connection_layer.json").read_text())
    report = {"rule": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, dict, str))},
              "layers": layer_stats(lay, classes, area),
              "s4_reference": {"S4_connected_storage_m3": s4["S4"]["connected_storage_m3"],
                               "S4eq_connected_storage_m3": s4["S4eq"]["connected_storage_m3"],
                               "S4_candidate_storage_m3": s4["S4"]["census"]["candidate_storage_m3"]},
              "deepenings": {}}
    print(json.dumps(report["layers"], indent=1), flush=True)
    for d in (float(x) for x in a.deepenings.split(",")):
        built, census, cs, router = design_layer(d, mesh, base, classes, lay, (bank_cells, crest, tide_cells, w_nodes))
        n = len(built)
        dep = {"census": census, "designs": {}, "drains": []}
        for b in built:
            dep["drains"].append({k: b[k] for k in ("rank", "k", "storage_m3", "reached_m3", "L", "benefit_per_m",
                                                    "width_m", "q_design_m3ps")}
                                 | {"outlet": int(cs["outlet"][b["k"]]), "dist_to_wetland_m": float(cs["dmin"][b["k"]]),
                                    "max_cut_m": float(b["route"]["cut"].max()),
                                    "culvert_m": float(sum(lk["length_m"] for lk in b["links"] if lk["culvert"]))})
        for f in FRACTIONS:
            m = int(math.ceil(f / 100 * n))
            label = f"S5_d{d:g}_f{f}"
            rep = summarise(built[:m], cs, router, ex["people"], ex["bcount"], label)
            rep["fraction_of_reachable"] = f
            rep["fraction_of_candidate_storage"] = rep["reached_storage_m3"] / max(census["candidate_storage_m3"], 1.0)
            for ref in ("S4", "S4eq"):                     # like for like: gross/gross and drained/drained
                g = s4[ref]["connected_storage_m3"]
                rep[f"gross_vs_{ref}"] = rep.get("storage_of_connected_depressions_m3", 0.0) / g
                rep[f"drained_vs_{ref}"] = rep["reached_storage_m3"] / (g - s4[ref]["residual_storage_m3"])
            dep["designs"][label] = rep
            if m:
                np.savez_compressed(out / "designs" / f"{label}.npz", **network_arrays(built[:m], d, label))
            print(json.dumps({k: v for k, v in rep.items() if k != "path_elements_by_class"}), flush=True)
        report["deepenings"][f"{d:g}"] = dep
        (out / "s5_layer.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {out / 's5_layer.json'}", flush=True)


if __name__ == "__main__":
    main()
