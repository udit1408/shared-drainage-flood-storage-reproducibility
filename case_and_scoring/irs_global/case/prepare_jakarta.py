"""Jakarta Pluit X-JKT case preparation (7 Nov 2026, Claude lab_research): static.npz, initial levels and quicklook on a
20 m UTM 48S grid, heights in m EGM2008 (= mean sea level, as cities/jakarta.py).

    PYTHONPATH=case python case/prepare_jakarta.py              # writes derived/jakarta_pluit/

A dedicated preparation (not case/prepare.py): Pluit is a pumped polder with a closed perimeter. Rules (all fixed here,
before any run):
- Domain: the area drained by the Pluit pumping station. JICA (2017) gives 42.1 km2 (34.2 km2 in North Jakarta) and
  places its southern end in Central Jakarta (Fig. 1, not digitised). Derived here, reproducibly: the 4-connected
  region containing Waduk Pluit that is bounded by the embanked Kanal Banjir Barat (west and south) and Ciliwung
  (east) - OSM ways named "Kanal Banjir Barat", "Ci Liwung", "Ciliwung", rasterised all-touched and dilated by one
  cell - and by the sea (WorldCover 2021 permanent water connected to the grid edge). These embanked floodways carry
  upstream water past the polder to the sea, so they are outside the domain and the perimeter is closed.
- Terrain: DeltaDTM v1.1 (bare earth, EGM2008, 1 arcsec), mean of the source pixels in each 20 m cell. Domain cells
  without DeltaDTM data take the nearest valid value. No subsidence shift (stated limit).
- Drains: OSM waterways river / canal / drain / stream / ditch inside the domain (the boundary floodways excluded)
  are burned DRAIN_DEPTH_M below the 5 x 5-cell minimum of the terrain (the common.py channel depths by type), one
  cell wide (wider only where an OSM width tag exceeds 1.5 cells); they are water cells (class 1, channel).
- Drain conditioning (X-JKT v2, 7 Nov 2026; v1 drains were not connected to Waduk Pluit, so the receiver never bound):
  (a) drains are rasterised all-touched, so every OSM line is edge-connected on the triangle mesh (v1: centre rule,
      diagonal steps touched only at corners);
  (b) culvert gaps: a drain/pond fragment not edge-connected to Waduk Pluit is joined to the connected network by the
      shortest straight 4-connected link if that link is <= GAP_MAX_CELLS cells (100 m, road and bridge crossings
      missing from OSM); link cells are drains of depth GAP_DEPTH_M;
  (c) grade: least-barrier paths from Waduk Pluit through the drain network (priority flood on bed, 4-connected);
      along each path a drain cell is lowered to the lowest bed upstream of it (breaching), so no drain cell sits
      above the drains it receives from. Breaching never goes below the Pluit pump start level (-2.30 m: water below
      it cannot be pumped). Ponds and Waduk Pluit are not changed and do not set breach levels.
  Counts and depth changes are written to prepare.json.
- Reservoirs: OSM natural=water polygons inside the domain are water cells. Waduk Pluit (the pump intake, 78 ha in
  OSM) has bed = PLUIT_START_EGM - PLUIT_DEPTH_M; other ponds bed = local terrain - POND_DEPTH_M.
- Classes: water 1, WorldCover built-up majority 2, cropland 3, tree/shrub/grass/wetland 4, bare 5. Manning n by
  WorldCover class (common.py defaults), water/channel 0.035.
- People: GHS-POP E2020 100 m (tile R10_C29), case/exposure.people (as every IRS city). Must be > 0 (lock A18 lesson).
- Initial state: water cells start at the Pluit pump start level (PLUIT_START_EGM) where the bed is below it, else
  dry; land dry.
- Datum: Priok Peil (PP, lowest sea level at Tanjung Priok, 1925) is taken as MSL - PP_OFFSET_M, i.e. mPP =
  EGM2008 + PP_OFFSET_M (assumed; the PP-MSL offset is not resolved from a public source). Pluit start-up level
  -1.70 mPP (JICA 2017: "they start up the pumps when the water level of Reservoir is around -1.70 mPP"); all pumps at
  >= -0.9 mPP (JICA Table 2).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, DEFAULTS, city_grid, derived, inputs, load_city  # noqa: E402
import exposure  # noqa: E402
import terrain as ter  # noqa: E402

PP_OFFSET_M = 0.60                     # mPP = m EGM2008 + 0.60 (assumed MSL = +0.60 mPP)
PLUIT_START_MPP = -1.70
PLUIT_ALL_PUMPS_MPP = -0.90
PLUIT_START_EGM = PLUIT_START_MPP - PP_OFFSET_M          # -2.30 m
PLUIT_DEPTH_M = 2.0
POND_DEPTH_M = 1.0
GAP_MAX_CELLS = 5
GAP_DEPTH_M = 1.0
BOUNDARY_NAMES = ("Kanal Banjir Barat", "Ci Liwung", "Ciliwung")
DRAIN_TYPES = ("river", "canal", "drain", "stream", "ditch")
PLUIT_LL = (106.7997, -6.1182)


N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def connected_to_pluit(net, pond):
    from scipy import ndimage
    lab, _ = ndimage.label(net | (pond == 1))
    keep = np.unique(lab[pond == 1]); keep = keep[keep > 0]
    return np.isin(lab, keep), lab


def bridge_gaps(drain, pond, dom):
    """(b): join fragments to the Pluit-connected network by straight 4-connected links <= GAP_MAX_CELLS."""
    from scipy import ndimage
    net = (drain > 0) | (pond == 2)
    n_links = 0; link_cells = 0
    for _ in range(200):
        conn, lab = connected_to_pluit(net, pond)
        dist, (ir, ic) = ndimage.distance_transform_edt(~conn, return_indices=True)
        best = {}
        frag = net & ~conn
        for r, cc in zip(*np.nonzero(frag & (dist <= GAP_MAX_CELLS))):
            k = lab[r, cc]
            if k not in best or dist[r, cc] < best[k][0]:
                best[k] = (dist[r, cc], r, cc)
        if not best:
            break
        for k, (d, r, cc) in best.items():
            tr, tc = ir[r, cc], ic[r, cc]
            path = [(r, cc)]
            while (r, cc) != (tr, tc):                      # 4-connected staircase: rows first, then columns
                if r != tr: r += 1 if tr > r else -1
                else: cc += 1 if tc > cc else -1
                path.append((r, cc))
            for pr, pc in path:
                if dom[pr, pc] and pond[pr, pc] == 0 and drain[pr, pc] == 0:
                    drain[pr, pc] = GAP_DEPTH_M; link_cells += 1
            n_links += 1
        net = (drain > 0) | (pond == 2)
    conn, _ = connected_to_pluit(net, pond)
    return drain, {"links": n_links, "link_cells": link_cells, "gap_max_cells": GAP_MAX_CELLS,
                   "net_cells": int(net.sum()), "net_cells_connected_to_pluit": int((net & conn).sum())}


def breach(bed, isdrain, pond, dom):
    """(c): priority flood from Waduk Pluit over the 4-connected network; each drain cell's downstream path is lowered
    to its bed where higher (breaching). Ponds and Pluit keep their beds and do not set breach levels."""
    import heapq
    net = isdrain | (pond > 0)
    ny, nx = bed.shape
    seen = pond == 1
    parent = np.full((ny, nx, 2), -1, np.int32)
    order = []
    h = [(float(bed[r, c]), int(r), int(c)) for r, c in zip(*np.nonzero(seen))]
    heapq.heapify(h)
    while h:
        _, r, c = heapq.heappop(h)
        order.append((r, c))
        for dr, dc in N4:
            a, b = r + dr, c + dc
            if 0 <= a < ny and 0 <= b < nx and net[a, b] and dom[a, b] and not seen[a, b]:
                seen[a, b] = True; parent[a, b] = (r, c)
                heapq.heappush(h, (max(float(bed[a, b]), float(bed[r, c])), a, b))
    new = bed.astype(np.float64).copy()
    for r, c in reversed(order):                              # leaves first
        pr, pc = parent[r, c]
        if pr < 0: continue
        src = max(new[r, c], PLUIT_START_EGM) if isdrain[r, c] else np.inf   # ponds/Pluit set no level; never below start
        if isdrain[pr, pc] and src < new[pr, pc]:
            new[pr, pc] = src
    low = new < bed - 1e-6
    return new.astype(bed.dtype), {"cells_lowered": int(low.sum()),
                                   "lowered_m_p50_p95_max": [float(np.percentile((bed - new)[low], q)) for q in (50, 95, 100)] if low.any() else [0, 0, 0],
                                   "network_cells_reached_from_pluit": int(seen.sum() - (pond == 1).sum())}


def osm_elements(c):
    return json.loads((inputs(c, "osm") / "osm_water.json").read_text())["elements"]


def way_xy(e, t):
    xs, ys = t.transform([p["lon"] for p in e["geometry"]], [p["lat"] for p in e["geometry"]])
    return list(zip(xs, ys))


def main():
    t0 = time.time()
    import rasterio
    import rasterio.features
    from pyproj import Transformer
    from rasterio.warp import Resampling, reproject
    from scipy import ndimage
    from shapely.geometry import LineString, Polygon

    c = load_city("jakarta_pluit")
    g = city_grid(c)
    out = derived(c)
    t = Transformer.from_crs(4326, g.crs, always_xy=True)
    rep = {"city": c["name"], "grid": g.to_dict(), "datum": "m EGM2008 (= MSL); mPP = EGM2008 + %.2f" % PP_OFFSET_M,
           "rules": __doc__.split("\n\n")[2]}
    el = osm_elements(c)

    # ---- terrain
    z = np.full((g.ny, g.nx), np.nan, np.float32)
    src_path = next(inputs(c, "deltadtm_2026-11").glob("DeltaDTM_v1_1_*.tif"))
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, 1), z, dst_transform=g.transform, dst_crs=f"EPSG:{g.crs}",
                  resampling=Resampling.average, src_nodata=s.nodata, dst_nodata=np.nan)
    wc_counts, major = ter.load_worldcover(c, g)

    # ---- domain
    bar = [LineString(way_xy(e, t)) for e in el if e["type"] == "way" and e.get("tags", {}).get("name") in BOUNDARY_NAMES
           and len(e.get("geometry", [])) > 1]
    barrier = rasterio.features.rasterize([(ln, 1) for ln in bar], out_shape=(g.ny, g.nx), transform=g.transform,
                                          all_touched=True).astype(bool)
    barrier = ndimage.binary_dilation(barrier)
    lab, _ = ndimage.label(major == 80)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    sea = np.isin(lab, edge[edge > 0])
    lab, _ = ndimage.label(~barrier & ~sea)
    pr, pc = g.rowcol(*t.transform(*PLUIT_LL))
    dom = lab == lab[pr, pc]
    if dom[0].any() or dom[-1].any() or dom[:, 0].any() or dom[:, -1].any():
        raise SystemExit("domain leaks to the grid edge: the boundary floodways do not close")
    rep["domain"] = {"km2": float(dom.sum() * g.cell ** 2 / 1e6), "pixels": int(dom.sum()), "triangles": int(2 * dom.sum()),
                     "jica_2017_km2": 42.1, "boundary_osm_ways": len(bar)}
    print(rep["domain"], f"t={time.time()-t0:.0f}s", flush=True)

    # ---- water: ponds / reservoirs and drains
    pond = np.zeros((g.ny, g.nx), np.int32)              # 0 none, 1 Waduk Pluit, 2 other ponds
    for e in el:
        tg = e.get("tags", {})
        if e["type"] != "way" or tg.get("natural") != "water" or len(e.get("geometry", [])) < 4:
            continue
        poly = Polygon(way_xy(e, t))
        if not poly.is_valid or poly.area <= 0:
            continue
        val = 1 if tg.get("name") == "Waduk Pluit" else 2
        m = rasterio.features.rasterize([(poly, 1)], out_shape=(g.ny, g.nx), transform=g.transform).astype(bool) & dom
        pond[m & (pond == 0)] = val
    zf = z.copy()
    hole = dom & ~np.isfinite(zf)
    if hole.any() or (~np.isfinite(zf)).any():
        idx = ndimage.distance_transform_edt(~np.isfinite(zf), return_distances=False, return_indices=True)
        zf = zf[idx[0], idx[1]]
    zmin5 = ndimage.minimum_filter(zf, size=5)
    depth_by = DEFAULTS["channel_depth_m"]
    width_by = DEFAULTS["channel_width_m"]
    drain = np.zeros((g.ny, g.nx), np.float32)           # burn depth per cell (0 = none)
    n_ways = 0
    for e in el:
        tg = e.get("tags", {})
        ww = tg.get("waterway")
        if e["type"] != "way" or ww not in DRAIN_TYPES or tg.get("name") in BOUNDARY_NAMES or len(e.get("geometry", [])) < 2:
            continue
        ln = LineString(way_xy(e, t))
        try:
            w = float(str(tg.get("width", "")).replace("m", "").strip())
        except ValueError:
            w = width_by.get(ww, 5.0)
        geom = ln.buffer(w / 2.0) if w > 1.5 * g.cell else ln
        m = rasterio.features.rasterize([(geom, 1)], out_shape=(g.ny, g.nx), transform=g.transform, all_touched=True).astype(bool)
        m &= dom
        if m.any():
            n_ways += 1
            drain = np.where(m, np.maximum(drain, depth_by.get(ww, 1.5)), drain)
    drain[pond > 0] = 0.0
    drain, rep["conditioning_gaps"] = bridge_gaps(drain, pond, dom)
    channel = (drain > 0) | (pond > 0)
    bed = zf.copy()
    bed = np.where(drain > 0, zmin5 - drain, bed)
    bed = np.where(pond == 2, zmin5 - POND_DEPTH_M, bed)
    bed = np.where(pond == 1, PLUIT_START_EGM - PLUIT_DEPTH_M, bed)
    bed, rep["conditioning_grade"] = breach(bed, drain > 0, pond, dom)
    rep["terrain"] = {"source": src_path.name, "deltadtm_valid_share_in_domain": float(np.isfinite(z[dom]).mean()),
                      "filled_from_nearest": int(hole.sum()),
                      "ground_p1_p50_p99_m": [float(np.percentile(zf[dom], q)) for q in (1, 50, 99)],
                      "drain_ways": n_ways, "drain_cells": int(((drain > 0) & dom).sum()),
                      "pluit_cells": int((pond == 1).sum()), "pluit_ha": float((pond == 1).sum() * g.cell ** 2 / 1e4),
                      "other_pond_cells": int((pond == 2).sum()),
                      "pluit_bed_m": PLUIT_START_EGM - PLUIT_DEPTH_M, "pluit_start_m": PLUIT_START_EGM}

    # ---- classes, roughness, people
    cls = np.full((g.ny, g.nx), 4, np.int16)
    cls[major == 50] = 2
    cls[major == 40] = 3
    cls[major == 60] = 5
    cls[channel] = 1
    manning = np.vectorize(lambda k: c["manning_by_wc"].get(int(k), c["manning_by_wc"].get(str(int(k)), 0.04)))(major)
    manning = np.where(channel, c["channel_n"], manning).astype(np.float32)
    people = exposure.people(c, g)
    rep["classes_km2"] = {CLASS_NAMES[k]: float(((cls == k) & dom).sum() * g.cell ** 2 / 1e6) for k in CLASS_NAMES}
    rep["people_domain"] = float(people[dom].sum())
    if rep["people_domain"] <= 0:
        raise SystemExit("people = 0 in the domain (lock A18 defect)")

    zeros_b = np.zeros((g.ny, g.nx), bool)
    zeros_f = np.zeros((g.ny, g.nx), np.float32)
    np.savez_compressed(out / "static.npz", z_dem=np.nan_to_num(z, nan=-99.0).astype(np.float32), z_dtm=zf.astype(np.float32),
                        z_bed=np.where(dom, bed, 0.0).astype(np.float32), z_filled=bed.astype(np.float32), major=major,
                        wc_counts=wc_counts, valid=dom, bwater=zeros_b, channel=channel & dom, ctype=zeros_f.astype(np.int8),
                        urban_channel=zeros_b, dyke=zeros_b, domain=dom, core=dom, extent=dom, hand=zeros_f,
                        acc_km2=zeros_f, receiver=zeros_b, cls=cls, manning=manning, people=people.astype(np.float32),
                        bcount=zeros_f, barea=zeros_f, recon_cells=zeros_b, recon_inv=np.full((g.ny, g.nx), np.nan, np.float32),
                        pond=pond, drain_depth=drain, grid=json.dumps(g.to_dict()))
    init = np.where(dom & channel & (bed < PLUIT_START_EGM), PLUIT_START_EGM, np.nan).astype(np.float32)
    np.save(out / "init_level.npy", init)
    rep["initial"] = {"wet_cells": int(np.isfinite(init).sum()),
                      "volume_m3": float(np.nansum(np.where(np.isfinite(init), init - bed, 0.0)) * g.cell ** 2)}
    quicklook(out, g, dom, bed, cls, pond)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (out / "prepare.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: rep[k] for k in ("domain", "terrain", "classes_km2", "people_domain", "initial")}, indent=1, default=float))


def quicklook(out, g, dom, bed, cls, pond):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.5))
    b = np.where(dom, bed, np.nan)
    im = ax[0].imshow(b, cmap="terrain", vmin=-3, vmax=8)
    fig.colorbar(im, ax=ax[0], shrink=0.7, label="bed (m EGM2008)")
    ax[0].contour(pond == 1, levels=[0.5], colors="r", linewidths=0.8)
    ax[0].set_title("X-JKT Pluit domain: bed; red = Waduk Pluit")
    ax[1].imshow(np.where(dom, cls, np.nan), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    ax[1].set_title("classes (1 water/drain, 2 built-up, 4 vegetated)")
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "quicklook.png", dpi=110)


if __name__ == "__main__":
    main()
