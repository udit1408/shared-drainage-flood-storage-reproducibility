"""Terrain burn layer on the v73 1 m DTM ("v73 + burn v1"), 25 Oct 2026.

    python case/terrain_burn.py [--underpass-depth 5.5] [--culverts open_box|all|off]
        -> derived/terrain/dtm_1m_burn_<name>.tif   burned DTM (the source inputs/terrain_v73/dtm_1m.tif is never written)
           derived/terrain/burn_<name>_delta_1m.tif burned minus source (m; 0 where untouched)
           derived/terrain/burn_<name>_manifest.json rules, counts, sha256, pit check
    <name> = v1 for the defaults (underpass 5.5 m, culverts open_box); other settings get v1-<hash>.
    python case/terrain_burn.py --version v2      # burn v2 = burn v1 + pump-site underpasses (rule 4 below)

Rules (fixed before any flood run with the burn; PREREGISTRATION.md A2 revision):
1. Underpasses (case/underpass.py selection and chains: vehicular OSM ways with tunnel=yes or "underpass" in the name,
   construction excluded; ways sharing end nodes merged). Carriageway width per chain: OSM `width` tag, else
   lanes x 3.5 m, else 7 m (one direction; dual carriageways are separate OSM ways). Pixels whose centre lies within
   width / 2 of the chain centreline (flat end caps) get target = z_ref(s) - d(s): d(s) = D min(1, min(s, L - s) / Lr),
   Lr = min(L / 2, D / 0.04) (flat deepest section, 1 in 25 linear ramps inside the tagged way length; shorter chains
   get a triangular profile), z_ref linear between the chain ends, each end = median DTM of road-presence pixels within
   100 m of the end and > 30 m from the chain. Burned z = min(z, target). No sump or pump is represented.
2. Culverts at the v73 road-drain crossings (2,597 MCG storm-line x surveyed-road points, no inverts; v73 flags them
   terrain_burn_permitted = false and holds "no buried-drain terrain carving"). Default `open_box`: only crossings whose
   drain is an OPEN DRAIN or BOX (531); pipe crossings (300-600 mm RCC etc.) are buried pipes, already in the stage-1
   drain network, and get no surface opening (`all` cuts every crossing). The drain geometry is not in the file, so
   the cut runs across the road: road direction = principal axis of road-presence pixels within 20 m; the cut is a
   2 m wide strip perpendicular to it, from 2 m before the first to 2 m after the last road pixel along the axis within
   +-25 m of the point. Invert = minimum DTM of non-road pixels on the cut axis (2 m wide) within +-15 m of the point
   (the drain-side ground); skipped if there are none. Burned z = min(z, invert) on the strip.
3. Road-below-plot (`--road-lower`, sensitivity) is applied at cell aggregation (case/terrain_v73.py --road-lower):
   road-presence pixels not touched by 1-2 are lowered by the given amount.
4. Burn v2 (25 Oct 2026, PREREGISTRATION.md amendment A4) = burn v1 + underpasses at pump sites (observations/
   pump_stations.csv, NHAI/PWD records) that are underpasses and are absent from the OSM underpass file. Listed in
   PUMP_UNDERPASSES with the decision for each; only entries with burn=True are burned. Geometry rule: the road through
   the pin (named OSM road in inputs/osm/osm_roads_mcg_for_road_relative_lowland.geojson; this file has no tunnel or
   lane tags) is taken per carriageway (each OSM way chain of that name passing within AXIS_R of the pin; dual
   carriageways are separate chains). The deepest flat section spans the crossing road: from 10 m before the first to
   10 m after the last intersection of the carriageway with any other non-service, non-residential OSM road within
   CROSS_R of the pin; a 1 in 25 ramp (D / 0.04 = 137.5 m) is added at each end, so L = flat + 2 x 137.5 m and the v1
   profile d(s) = D min(1, min(s, L - s) / Lr) gives exactly a flat section with the two ramps. Width, reference
   level (median road DTM 30-100 m beyond each end) and pixel rule are those of rule 1 (no lanes tag -> 7 m per
   carriageway). Mahavir Chowk (PWD pump) and Naharpur are not burned (see PUMP_UNDERPASSES).
5. Burn v2b (A4 third revision) = burn v2 + pit caps: closed depressions of the v73 DTM deeper than 2 m and smaller
   than 2,000 m2 that are not underpasses, culverts, ponds, wetlands or mapped water are filled to their spill level
   (case/pit_cap.py -> derived/terrain/pitcap_fill_1m.tif); applied before the burns. Underpass kerbs and inlets are
   case/run options (gurugram_case.UNDERPASS_KERB_M, run_case --underpass-inlets), not part of the DTM.
Pit check: in 2048 px tiles holding burned pixels (256 px margin), depressions are found by morphological
reconstruction (fill); sinks = connected filled areas deeper than 0.05 m with >= 4 px; counted before vs after.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
import shapely.ops
from rasterio.windows import Window, from_bounds

import underpass as up

REPO = Path(__file__).resolve().parents[1]
T73 = REPO / "inputs/terrain_v73"
OUT = REPO / "derived/terrain"
LANE_M, DEFAULT_WIDTH_M = 3.5, 7.0
CULVERT_W, CULVERT_SEARCH, CULVERT_INVERT_R, ROAD_PCA_R = 2.0, 25.0, 15.0, 20.0
BURN_VERSION = 1
OSM_ROADS = REPO / "inputs/osm/osm_roads_mcg_for_road_relative_lowland.geojson"
AXIS_R, CROSS_R, FLAT_PAD = 30.0, 80.0, 10.0
NOT_CROSSING = {"service", "residential", "living_street", "footway", "path", "track", "pedestrian", "steps",
                "cycleway", "unclassified"}
# burn v2 additions (A4). Decisions were taken from the 1 m DTM / road geometry before any burn-v2 run.
PUMP_UNDERPASSES = [
    {"site_id": "PS20", "name": "Vatika Chowk, Ch. 5+033 Vatika Chowk underpass (NHAI PD Rewari, NH-248A)",
     "lat": 28.401495, "lon": 77.044992, "road": "Sohna Road", "burn": True,
     "why": "NH-248A chainage => underpass along Sohna Road under the Golf Course Extension Road / SPR crossing; "
            "absent from the OSM underpass file (nearest tagged way 1.7 km); the v73 DTM shows the junction at deck "
            "level (no depressed carriageway), i.e. the underpass is missing from the DTM"},
    {"site_id": "PS18", "name": "Mahavir Chowk (PWD & BR, D.G set)", "lat": 28.463796, "lon": 77.0334711,
     "road": None, "burn": False,
     "why": "pump record does not say underpass; within 250 m the 1 m DTM shows no linear depressed carriageway and "
            "the OSM/road-presence geometry shows an at-grade junction (Mehrauli-Gurgaon Road x Bus Stand Road); "
            "a report says 'Mahavir Chowk underpass closed' but no underpass geometry exists in the sources -> not burned"},
    {"site_id": None, "name": "Medanta-Jharsa Chowk underpass (catalogue pin 28.4390 N, 77.0410 E; coordinator request)",
     "lat": 28.439, "lon": 77.041, "road": None, "burn": False,
     "why": "the pin (3-decimal catalogue precision) lies on no public road: nearest OSM public road is Chowdhury "
            "Bakhtawar Singh Road 150 m away, whose DTM profile within +-500 m of the pin's projection is a smooth "
            "grade (no depressed carriageway); v73 road presence has no road at the pin; the only tagged tunnel nearby "
            "is OSM way 1082242526 (service, access=private, 89 m, 45 m away; a campus access ramp, excluded by the v1 "
            "rule). The DTM already holds closed depressions of 2-5 m 50-200 m SW of the pin (model 1.20 m within 50 m). "
            "No road axis through the pin -> rule 4 cannot place the carriageway -> not burned pending a verified axis"},
    {"site_id": None, "name": "Naharpur underpass (news report G2026_0824)", "lat": None, "lon": None, "road": None,
     "burn": False,
     "why": "no verified location in the read-only sources (flood_agents, flood_Agent_parallel) -> not burned"},
]


def chain_geoms(version: str = "v2", depth: float = 5.5, culverts: str = "open_box") -> list[dict]:
    """Burned underpass chains of a built layer (same order as its manifest chain table): name, LineString, length,
    ramp length, width. Used for the kerb and inlet options (case side)."""
    man = json.loads(paths(depth, culverts, version)["manifest"].read_text())
    els = json.loads(up.OSM.read_text())["elements"]
    ways, _ = up.select_ways(els)
    lines = up._lines(ways)
    merged = shapely.line_merge(shapely.MultiLineString(lines))
    chains = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    if version in ("v2", "v2b"):
        chains = chains + pump_underpass_chains()[0]
    rows = man["underpass"]["chain_table"]
    assert len(rows) == len(chains), (len(rows), len(chains))
    out = []
    for c, r in zip(chains, rows):
        if r.get("pixels"):
            out.append({"chain": r["chain"], "name": ", ".join(r["names"]) or f"unnamed chain {r['chain']}", "line": c,
                        "length_m": c.length, "ramp_m": min(c.length / 2.0, depth / up.GRADIENT), "width_m": r["width_m"]})
    return out


def name_for(depth: float, culverts: str, version: str = "v1") -> str:
    if depth == 5.5 and culverts == "open_box":
        return version
    return f"{version}-" + hashlib.sha1(json.dumps([depth, culverts, BURN_VERSION]).encode()).hexdigest()[:8]


def paths(depth: float, culverts: str, version: str = "v1") -> dict:
    n = name_for(depth, culverts, version)
    return {"name": n, "dtm": OUT / f"dtm_1m_burn_{n}.tif", "delta": OUT / f"burn_{n}_delta_1m.tif",
            "manifest": OUT / f"burn_{n}_manifest.json"}


def _width(tags_list) -> tuple[float, str]:
    for t in tags_list:
        w = t.get("width")
        if w:
            try:
                return float(str(w).split()[0]), "width tag"
            except ValueError:
                pass
    lanes = []
    for t in tags_list:
        try:
            lanes.append(float(t.get("lanes")))
        except (TypeError, ValueError):
            pass
    if lanes:
        return max(lanes) * LANE_M, "lanes x 3.5 m"
    return DEFAULT_WIDTH_M, "default 7 m"


def underpass_targets(src, rsrc, depth: float) -> tuple[list, list]:
    """List of (window, target array with NaN) per chain, and the chain table."""
    els = json.loads(up.OSM.read_text())["elements"]
    ways, reasons = up.select_ways(els)
    lines = up._lines(ways)
    merged = shapely.line_merge(shapely.MultiLineString(lines))
    chains = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    members = [[w["tags"] for w, ln in zip(ways, lines) if c.buffer(0.5).covers(ln)] for c in chains]
    out, rows = burn_chains(src, rsrc, depth, chains, members)
    return out, rows, {"ways_kept": len(ways), "selection": reasons, "chains": len(chains)}


def pump_underpass_chains() -> tuple[list, list, list]:
    """Burn-v2 chains (rule 4): per carriageway of the named road through each pin with burn=True."""
    from pyproj import Transformer

    T = Transformer.from_crs(4326, 32643, always_xy=True)
    feats = [f for f in json.loads(OSM_ROADS.read_text())["features"] if f["geometry"]["type"] == "LineString"]

    def line(f):
        c = [p[:2] for p in f["geometry"]["coordinates"]]
        x, y = T.transform([p[0] for p in c], [p[1] for p in c])
        return shapely.LineString(list(zip(x, y)))

    chains, members, info = [], [], []
    for site in PUMP_UNDERPASSES:
        rec = {k: site[k] for k in ("site_id", "name", "burn", "why")}
        if not site["burn"]:
            info.append(rec)
            continue
        pin = shapely.Point(*T.transform(site["lon"], site["lat"]))
        near = [(f, line(f)) for f in feats if f["properties"]["name"] == site["road"]]
        near = [(f, ln) for f, ln in near if ln.distance(pin) < 1500.0]
        merged = shapely.line_merge(shapely.MultiLineString([ln for _f, ln in near]))
        carr = [g for g in (merged.geoms if hasattr(merged, "geoms") else [merged]) if g.distance(pin) <= AXIS_R]
        cross = [line(f) for f in feats if f["properties"]["highway"] not in NOT_CROSSING
                 and f["properties"]["name"] != site["road"]]
        cross = [ln for ln in cross if ln.distance(pin) <= CROSS_R]
        rec["carriageways"] = []
        for g in carr:
            sp = g.project(pin)
            ss = []
            for ln in cross:
                ip = g.intersection(ln)
                for q in getattr(ip, "geoms", [ip]):
                    if not q.is_empty and q.geom_type == "Point" and abs(g.project(q) - sp) <= CROSS_R:
                        ss.append(g.project(q))
            if not ss:
                rec["carriageways"].append({"skipped": "no crossing road within CROSS_R"})
                continue
            ramp = 5.5 / up.GRADIENT
            s0, s1 = min(ss) - FLAT_PAD - ramp, max(ss) + FLAT_PAD + ramp
            c = shapely.ops.substring(g, max(s0, 0.0), min(s1, g.length))
            chains.append(c)
            members.append([{"name": site["road"], "pump_site": site["site_id"]}])
            rec["carriageways"].append({"length_m": c.length, "flat_m": max(ss) - min(ss) + 2 * FLAT_PAD,
                                        "n_crossings": len(ss), "pin_offset_m": g.distance(pin),
                                        "truncated": bool(s0 < 0 or s1 > g.length)})
        info.append(rec)
    return chains, members, info


def burn_chains(src, rsrc, depth: float, chains: list, members_list: list) -> tuple[list, list]:
    b = src.bounds
    out, rows = [], []
    for i, (c, members) in enumerate(zip(chains, members_list)):
        width, wsrc = _width(members)
        L = c.length
        (x0, y0), (x1, y1) = c.coords[0], c.coords[-1]
        row = {"chain": i, "length_m": L, "width_m": width, "width_source": wsrc,
               "names": sorted({t.get("name", "") for t in members if t.get("name")}), "pixels": 0}
        poly = c.buffer(width / 2.0, cap_style="flat")
        pb = poly.bounds
        if not (b.left < pb[0] and pb[2] < b.right and b.bottom < pb[1] and pb[3] < b.top):
            row["skipped"] = "outside the DTM"
            rows.append(row)
            continue
        z0, z1 = up._end_level(src, rsrc, x0, y0, c), up._end_level(src, rsrc, x1, y1, c)
        row.update(z_end0_m=z0, z_end1_m=z1)
        if not (np.isfinite(z0) and np.isfinite(z1)):
            row["skipped"] = "no surrounding road level"
            rows.append(row)
            continue
        w = from_bounds(*pb, src.transform).round_offsets().round_lengths()
        w = Window(w.col_off, w.row_off, w.width + 1, w.height + 1)
        t = src.window_transform(w)
        inside = rasterio.features.geometry_mask([poly], (int(w.height), int(w.width)), t, invert=True)
        rr, cc = np.nonzero(inside)
        xs, ys = t * (cc + 0.5, rr + 0.5)
        s = shapely.line_locate_point(c, shapely.points(np.column_stack([xs, ys])))
        lr = min(L / 2.0, depth / up.GRADIENT)
        d = depth * np.minimum(1.0, np.minimum(s, L - s) / lr)
        tgt = np.full(inside.shape, np.nan)
        tgt[rr, cc] = z0 + (z1 - z0) * s / L - d
        row["pixels"] = int(inside.sum())
        row["ramp_length_m"] = lr
        out.append((w, tgt))
        rows.append(row)
    return out, rows


def culvert_targets(src, rsrc, mode: str) -> tuple[list, dict]:
    feats = json.loads((T73 / "road_drain_crossings.geojson").read_text())["features"]
    out = []
    stats = {"crossings": len(feats), "selected": 0, "cut": 0, "skipped_no_road": 0, "skipped_no_invert": 0,
             "lowering_m": []}
    if mode == "off":
        return out, stats
    for f in feats:
        dp = f["properties"].get("drain_properties", {})
        kind = str(dp.get("DIA_METER", "")).upper()
        if mode == "open_box" and kind not in ("OPEN DRAIN", "BOX"):
            continue
        stats["selected"] += 1
        x, y = f["geometry"]["coordinates"][:2]
        R = CULVERT_SEARCH + 2
        w = from_bounds(x - R, y - R, x + R, y + R, src.transform).round_offsets().round_lengths()
        z = src.read(1, window=w, masked=True).astype(float)
        rd = rsrc.read(1, window=w, boundless=True, fill_value=0)[: z.shape[0], : z.shape[1]] == 1
        t = src.window_transform(w)
        rows, cols = np.indices(z.shape)
        xs, ys = t * (cols + 0.5, rows + 0.5)
        dx, dy = xs - x, ys - y
        near = (np.hypot(dx, dy) <= ROAD_PCA_R) & rd
        if near.sum() < 10:
            stats["skipped_no_road"] += 1
            continue
        P = np.column_stack([dx[near], dy[near]])
        P = P - P.mean(0)
        evals, evecs = np.linalg.eigh(P.T @ P)
        road_dir = evecs[:, 1]                     # principal axis = along the road
        ax = np.array([-road_dir[1], road_dir[0]])  # cut axis = across the road
        u = dx * ax[0] + dy * ax[1]                 # along the cut
        v = dx * road_dir[0] + dy * road_dir[1]     # lateral
        strip = (np.abs(v) <= CULVERT_W / 2.0) & (np.abs(u) <= CULVERT_SEARCH)
        on_road = strip & rd
        if not on_road.any():
            stats["skipped_no_road"] += 1
            continue
        u0, u1 = u[on_road].min() - 2.0, u[on_road].max() + 2.0
        side = strip & ~rd & (np.abs(u) <= CULVERT_INVERT_R) & ~np.ma.getmaskarray(z)
        if not side.any():
            stats["skipped_no_invert"] += 1
            continue
        inv = float(z.data[side].min())
        cut = strip & (u >= u0) & (u <= u1) & ~np.ma.getmaskarray(z)
        tgt = np.where(cut, inv, np.nan)
        lowering = np.where(cut, z.data - inv, 0.0)
        stats["lowering_m"].append(float(lowering.max()))
        stats["cut"] += 1
        out.append((w, tgt))
    lw = np.array(stats.pop("lowering_m") or [0.0])
    stats["max_lowering_p50_p95_max_m"] = [float(np.percentile(lw, q)) for q in (50, 95, 100)]
    return out, stats


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def pit_check(src_path: Path, dtm_path: Path, delta_path: Path) -> dict:
    from scipy import ndimage
    from skimage.morphology import reconstruction

    TILE, M = 2048, 256
    res = {"tiles": 0, "sinks_before": 0, "sinks_after": 0, "sink_area_before_m2": 0.0, "sink_area_after_m2": 0.0,
           "sink_volume_before_m3": 0.0, "sink_volume_after_m3": 0.0}
    with rasterio.open(src_path) as s0, rasterio.open(dtm_path) as s1, rasterio.open(delta_path) as sd:
        H, W = s0.height, s0.width
        for r0 in range(0, H, TILE):
            for c0 in range(0, W, TILE):
                core = Window(c0, r0, min(TILE, W - c0), min(TILE, H - r0))
                if not np.any(sd.read(1, window=core) != 0):
                    continue
                res["tiles"] += 1
                big = Window(max(c0 - M, 0), max(r0 - M, 0), 0, 0)
                big = Window(big.col_off, big.row_off, min(c0 + TILE + M, W) - big.col_off, min(r0 + TILE + M, H) - big.row_off)
                cr0, cc0 = r0 - big.row_off, c0 - big.col_off
                for key, s in (("before", s0), ("after", s1)):
                    z = s.read(1, window=big, masked=True)
                    valid = ~np.ma.getmaskarray(z)
                    zz = np.where(valid, z.data, np.nan).astype(np.float64)
                    fillv = np.nanmax(zz) + 1.0
                    zz = np.where(valid, zz, -1e4)          # nodata acts as an outlet
                    seed = np.full(zz.shape, fillv)
                    seed[0, :], seed[-1, :], seed[:, 0], seed[:, -1] = zz[0, :], zz[-1, :], zz[:, 0], zz[:, -1]
                    seed = np.maximum(seed, zz)
                    filled = reconstruction(seed, zz, method="erosion")
                    dep = filled - zz
                    lab, n = ndimage.label(dep > 0.05)
                    if n == 0:
                        continue
                    sizes = ndimage.sum(np.ones_like(dep), lab, index=np.arange(1, n + 1))
                    keep = np.flatnonzero(sizes >= 4) + 1
                    incore = np.zeros(n + 1, bool)
                    cl = lab[cr0:cr0 + core.height, cc0:cc0 + core.width]
                    incore[np.unique(cl)] = True
                    keep = keep[incore[keep]]
                    m = np.isin(lab, keep)
                    mc = m[cr0:cr0 + core.height, cc0:cc0 + core.width]
                    res[f"sinks_{key}"] += int(keep.size)
                    res[f"sink_area_{key}_m2"] += float(mc.sum())
                    res[f"sink_volume_{key}_m3"] += float(dep[cr0:cr0 + core.height, cc0:cc0 + core.width][mc].sum())
    res["note"] = ("tiles holding burned pixels only; sinks = filled depressions > 0.05 m deep, >= 4 px, counted in the "
                   "tile core; underpasses are closed depressions by design (pumped in reality)")
    return res


def build(depth: float = 5.5, culverts: str = "open_box", pits: bool = True, version: str = "v1") -> dict:
    assert version in ("v1", "v2", "v2b"), version
    p = paths(depth, culverts, version)
    if p["manifest"].exists() and p["dtm"].exists():
        return json.loads(p["manifest"].read_text())
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(T73 / "dtm_1m.tif") as src, rasterio.open(T73 / "road_presence_1m.tif") as rsrc:
        ups, chain_rows, sel = underpass_targets(src, rsrc, depth) if depth > 0 else ([], [], {})
        v2 = {}
        if version in ("v2", "v2b") and depth > 0:
            pch, pmem, pinfo = pump_underpass_chains()
            pups, prows = burn_chains(src, rsrc, depth, pch, pmem)
            for r in prows:
                r["chain"] = f"pump-{r['chain']}"
            ups, chain_rows = ups + pups, chain_rows + prows
            v2 = {"rule": "burn v1 + pump-site underpasses (rule 4; PREREGISTRATION.md A4)", "sites": pinfo,
                  "chains": prows, "osm_roads": {"path": str(OSM_ROADS.relative_to(REPO)), "sha256": _sha(OSM_ROADS)}}
        cuts, cstats = culvert_targets(src, rsrc, culverts)
        prof = src.profile.copy()
        prof.update(compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        dprof = prof.copy()
        dprof.update(nodata=None)
        burns = [("underpass", w, t) for w, t in ups] + [("culvert", w, t) for w, t in cuts]
        capsrc = rasterio.open(OUT / "pitcap_fill_1m.tif") if version == "v2b" else None   # rule 5 (case/pit_cap.py)
        cap_px, cap_vol = 0, 0.0
        counts = {"underpass": 0, "culvert": 0}
        vol = {"underpass": 0.0, "culvert": 0.0}
        H = src.height
        with rasterio.open(p["dtm"], "w", **prof) as dst, rasterio.open(p["delta"], "w", **dprof) as ddst:
            STRIP = 512
            for r0 in range(0, H, STRIP):
                win = Window(0, r0, src.width, min(STRIP, H - r0))
                z = src.read(1, window=win)
                valid = z != src.nodata
                znew = z.astype(np.float64)
                if capsrc is not None:                    # pit caps first (raise to spill level), then the burns
                    cap = capsrc.read(1, window=win).astype(np.float64)
                    mc = valid & (cap > znew)
                    cap_px += int(mc.sum())
                    cap_vol += float((cap[mc] - znew[mc]).sum())
                    znew[mc] = cap[mc]
                for kind, w, tgt in burns:
                    a0, a1 = max(int(w.row_off), r0), min(int(w.row_off + w.height), r0 + win.height)
                    if a0 >= a1:
                        continue
                    sub = tgt[a0 - int(w.row_off): a1 - int(w.row_off)]
                    c0 = int(w.col_off)
                    blk = znew[a0 - r0: a1 - r0, c0: c0 + sub.shape[1]]
                    vb = valid[a0 - r0: a1 - r0, c0: c0 + sub.shape[1]]
                    m = np.isfinite(sub) & vb & (sub < blk)
                    counts[kind] += int(m.sum())
                    vol[kind] += float((blk[m] - sub[m]).sum())
                    blk[m] = sub[m]
                delta = np.where(valid, znew - z, 0.0).astype(np.float32)
                dst.write(np.where(valid, znew, src.nodata).astype(np.float32), 1, window=win)
                ddst.write(delta, 1, window=win)
    man = {"version": f"v73 + burn {p['name']}", "built": time.strftime("%Y-%m-%d %H:%M"), "rules": __doc__,
           "source_dtm": {"path": "inputs/terrain_v73/dtm_1m.tif",
                          "sha256": "0f82557574868c05f30435d4221d19a1b8cbdabe4ca37a2e25760d2137d96094"},
           "underpass": {"depth_m": depth, "gradient": up.GRADIENT, **sel,
                         "chains_burned": sum(1 for r in chain_rows if r.get("pixels")),
                         "burned_length_km": sum(r["length_m"] for r in chain_rows if r.get("pixels")) / 1e3,
                         "pixels_lowered": counts["underpass"], "volume_below_source_m3": vol["underpass"],
                         "chain_table": chain_rows},
           "burn_v2_additions": v2 or None,
           "pit_caps": ({"rule": "rule 5: v73 closed depressions > 2 m deep and < 2,000 m2, not underpass/culvert/pond/"
                                 "wetland/water, filled to spill level (case/pit_cap.py; derived/terrain/pitcap_table.csv)",
                         "summary": json.loads((OUT / "pitcap_summary.json").read_text()) | {"rule": "see case/pit_cap.py"},
                         "pixels_raised": cap_px, "volume_raised_m3": cap_vol} if version == "v2b" else None),
           "culverts": {"mode": culverts, "width_m": CULVERT_W, **cstats, "pixels_lowered": counts["culvert"],
                        "volume_below_source_m3": vol["culvert"]},
           "files": {k: {"path": str(p[k].relative_to(REPO)), "sha256": _sha(p[k])} for k in ("dtm", "delta")},
           "build_s": round(time.time() - t0, 1)}
    if pits:
        man["pit_check"] = pit_check(T73 / "dtm_1m.tif", p["dtm"], p["delta"])
    p["manifest"].write_text(json.dumps(man, indent=1, default=float))
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--underpass-depth", type=float, default=5.5)
    ap.add_argument("--culverts", default="open_box", choices=["open_box", "all", "off"])
    ap.add_argument("--no-pits", action="store_true")
    ap.add_argument("--version", default="v1", choices=["v1", "v2", "v2b"])
    a = ap.parse_args()
    man = build(a.underpass_depth, a.culverts, not a.no_pits, a.version)
    print(json.dumps({k: (v if k not in ("underpass", "rules") else {kk: vv for kk, vv in v.items() if kk != "chain_table"})
                      for k, v in man.items() if k != "rules"}, indent=1, default=float))


if __name__ == "__main__":
    main()
