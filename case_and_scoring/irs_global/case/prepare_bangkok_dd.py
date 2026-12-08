"""Bangkok Din Daeng polder X-BKK case preparation (9 Nov 2026, Claude lab_research; lock A35): static.npz, initial levels,
pump-station intakes and quicklook on the derived/bangkok 30 m UTM 47N grid (cropped), heights in m MSL.

    PYTHONPATH=case python case/prepare_bangkok_dd.py           # writes derived/bangkok_dd/

A dedicated preparation (as case/prepare_jakarta.py): the polder has a closed perimeter. Rules (all fixed here, before any
run):
- Domain: the 4-connected region containing Din Daeng (100.560 E, 13.775 N) bounded by the OSM ways named Khlong Saen
  Saep, Khlong Lat Phrao, Khlong Bang Sue and Khlong Prem Prachakon (English or Thai name), rasterised all-touched and
  dilated by one cell. Where two of them do not meet inside the window (only Prem Prachakon -> Saen Saep, 1.05 km, the
  real link being Khlong Phadung Krung Kasem / SRT railway), the gap is closed by the straight segment from the end of
  the first to the nearest point of the second. The boundary khlongs are outside the domain (the receivers).
- Terrain: DeltaDTM v1.1 (bare earth, EGM2008 = Thai MSL here, 1 arcsec; tile N13E100, inputs/bangkok/deltadtm_2026-11),
  mean of the source pixels in each 30 m cell (as X-JKT); gaps take the nearest valid value. The Copernicus DSM->DTM
  of derived/bangkok was rejected: its polder median is 4.4 m MSL (building residue) against 1.7 m in DeltaDTM.
  No subsidence shift.
- Drains: OSM waterways river / canal / drain / stream / ditch inside the domain (boundary khlongs excluded) burned
  DRAIN_DEPTH below the 5 x 5-cell terrain minimum (common.py depths by type), all-touched, wider where the OSM width tag
  exceeds 1.5 cells; water cells (class 1).
- Ponds: OSM natural=water polygons inside the domain; bed = 5 x 5 terrain minimum - POND_DEPTH_M, except Bueng Makkasan
  (the polder's retention pond, 350,000 m3, JICA Table 3.14 text), whose bed is lowered so that its volume below the
  local ground (5 x 5 minimum) is 350,000 m3.
- Pump stations (intakes): drain / pond cells within OUTLET_CELLS of a boundary-khlong cell, grouped by the nearest
  boundary khlong (S = Saen Saep, E = Lat Phrao, N = Bang Sue, W = Prem Prachakon); the closure segment is a barrier,
  never an outlet. The JICA stations
  that pump to the major khlongs total 39 m3/s (P1 14, P2 9, P4 8, P6 2, P7 6); their positions are not public, so the
  39 m3/s is split between the four outlet groups in proportion to the area each drains (cells assigned to the outlet
  group reached first by a priority flood on bed from the outlets, 4-connected over the whole domain). Station start
  level START_M (assumed internal operating level, m MSL).
- Drain conditioning (as X-JKT v2): fragments joined to the outlet-connected network by straight links <= GAP_MAX_CELLS
  (culverts missing from OSM); each drain cell's path to an outlet is breached so no drain sits above those it receives
  from, never below START_M.
- Classes: water 1, WorldCover built-up 2, cropland 3, tree/shrub/grass/wetland 4, bare 5. Manning by WorldCover class
  (common.py defaults), channels channel_n. People: derived/bangkok people (GHS-POP E2020 100 m), cropped.
- Initial state: drain / pond cells start at START_M where the bed is below it; land dry.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, DEFAULTS, derived, inputs, load_city  # noqa: E402

BOUNDARY = {"S": ("Khlong Saen Saep", "คลองแสนแสบ"), "E": ("Khlong Lat Phrao", "คลองลาดพร้าว"),
            "N": ("Khlong Bang Sue", "คลองบางซื่อ"), "W": ("Khlong Prem Prachakon", "คลองเปรมประชากร")}
CLOSURES = (("W", "S"),)                      # the only pair that does not meet inside the window (checked)
DIN_DAENG_LL = (100.560, 13.775)
MAKKASAN = ("Bueng Makkasan", "บึงมักกะสัน")
MAKKASAN_M3 = 350000.0
POND_DEPTH_M = 1.0
OUTLET_CELLS = 2
GAP_MAX_CELLS = 5
GAP_DEPTH_M = 1.0
START_M = 0.0                                  # m MSL, assumed internal operating (pump start) level
PUMPS_TOTAL_M3PS = 39.0
DRAIN_TYPES = ("river", "canal", "drain", "stream", "ditch")
N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def bname(tags):
    for k, (en, th) in BOUNDARY.items():
        if tags.get("name:en") == en or tags.get("name") == th or tags.get("name") == en:
            return k
    return None


def priority_assign(bed, net_or_dom, seeds_lab):
    """Priority flood on bed from labelled seeds over net_or_dom (4-connected); returns label per cell and parent."""
    import heapq
    ny, nx = bed.shape
    lab = seeds_lab.copy()
    parent = np.full((ny, nx, 2), -1, np.int32)
    h = [(float(bed[r, c]), int(r), int(c)) for r, c in zip(*np.nonzero(lab > 0))]
    heapq.heapify(h)
    order = []
    while h:
        z, r, c = heapq.heappop(h)
        order.append((r, c))
        for dr, dc in N4:
            a, b = r + dr, c + dc
            if 0 <= a < ny and 0 <= b < nx and net_or_dom[a, b] and lab[a, b] == 0:
                lab[a, b] = lab[r, c]; parent[a, b] = (r, c)
                heapq.heappush(h, (max(float(bed[a, b]), z), a, b))
    return lab, parent, order


def main():
    t0 = time.time()
    import rasterio
    import rasterio.features
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from scipy import ndimage
    from shapely.geometry import LineString, Point, Polygon, box
    from shapely.ops import nearest_points, unary_union

    c = load_city("bangkok_dd")
    out = derived(c)
    src = np.load(Path(__file__).resolve().parents[1] / "derived/bangkok/static.npz")
    gp = json.loads(str(src["grid"]))
    t = Transformer.from_crs(4326, gp["crs"], always_xy=True)
    (lo0, la0, lo1, la1) = c["bbox_ll"]
    x0, y1 = t.transform(lo0, la1); x1, y0 = t.transform(lo1, la0)
    c0 = int((x0 - gp["x0"]) // gp["cell"]); c1 = int((x1 - gp["x0"]) // gp["cell"]) + 1
    r0 = int((gp["y1"] - y1) // gp["cell"]); r1 = int((gp["y1"] - y0) // gp["cell"]) + 1
    g = {"crs": gp["crs"], "x0": gp["x0"] + c0 * gp["cell"], "y1": gp["y1"] - r0 * gp["cell"], "cell": gp["cell"],
         "nx": c1 - c0, "ny": r1 - r0}
    cell, ny, nx = g["cell"], g["ny"], g["nx"]
    tr = from_origin(g["x0"], g["y1"], cell, cell)
    crop = lambda a: np.asarray(a)[r0:r1, c0:c1]                       # noqa: E731
    rep = {"city": c["name"], "grid": g, "parent_grid": gp, "crop_rows_cols": [r0, r1, c0, c1],
           "datum": "m MSL (Thai datum = EGM2008, as cities/bangkok.py)", "rules": __doc__.split("\n\n")[1]}
    el = json.loads((inputs(c, "osm") / "osm_water.json").read_text())["elements"]
    xy = lambda e: [t.transform(p["lon"], p["lat"]) for p in e["geometry"]]   # noqa: E731

    # ---- domain
    win = box(g["x0"], g["y1"] - ny * cell, g["x0"] + nx * cell, g["y1"])
    lines = {}
    for e in el:
        k = bname(e.get("tags", {}))
        if k and e["type"] == "way" and len(e.get("geometry", [])) > 1:
            lines.setdefault(k, []).append(LineString(xy(e)))
    U = {k: unary_union(v).intersection(win) for k, v in lines.items()}
    segs = []
    for a, b in CLOSURES:
        ends = [Point(q) for gg in getattr(U[a], "geoms", [U[a]]) for q in (gg.coords[0], gg.coords[-1])]
        best = min(ends, key=lambda p: p.distance(U[b]))
        segs.append((b, LineString([best, nearest_points(best, U[b])[1]])))
    for (k1, k2) in (("N", "E"), ("E", "S"), ("W", "N")):
        if U[k1].distance(U[k2]) > 1.0:
            raise SystemExit(f"boundary khlongs {k1}/{k2} do not meet: add a declared closure")
    bar_k = np.zeros((ny, nx), np.int8)
    for i, k in enumerate("SENW", start=1):
        m = rasterio.features.rasterize([(gg, 1) for gg in lines[k]], out_shape=(ny, nx), transform=tr, all_touched=True).astype(bool)
        bar_k[m & (bar_k == 0)] = i
    m = rasterio.features.rasterize([(s_, 1) for _, s_ in segs], out_shape=(ny, nx), transform=tr, all_touched=True).astype(bool)
    bar_k[m & (bar_k == 0)] = 5                      # closure: barrier only, never a pump outlet
    barrier = ndimage.binary_dilation(bar_k > 0)
    lab, _ = ndimage.label(~barrier)
    px, py = t.transform(*DIN_DAENG_LL)
    pr, pc = int((g["y1"] - py) // cell), int((px - g["x0"]) // cell)
    dom = lab == lab[pr, pc]
    if dom[0].any() or dom[-1].any() or dom[:, 0].any() or dom[:, -1].any():
        raise SystemExit("domain leaks to the window edge")
    rep["domain"] = {"km2": float(dom.sum() * cell ** 2 / 1e6), "pixels": int(dom.sum()), "triangles": int(2 * dom.sum()),
                     "closures": [{"to": k, "length_m": round(s.length, 1)} for k, s in segs]}

    # ---- terrain, ponds, drains
    from rasterio.warp import Resampling, reproject
    z = np.full((ny, nx), np.nan, np.float32)
    dpath = next(inputs(c, "deltadtm_2026-11").glob("DeltaDTM_v1_1_*.tif"))
    with rasterio.open(dpath) as s_:
        reproject(rasterio.band(s_, 1), z, dst_transform=tr, dst_crs=f"EPSG:{g['crs']}", resampling=Resampling.average,
                  src_nodata=s_.nodata, dst_nodata=np.nan)
    hole = ~np.isfinite(z)
    rep["terrain_source"] = {"file": dpath.name, "valid_share_in_window": float(np.isfinite(z).mean())}
    if hole.any():
        idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
        z = z[idx[0], idx[1]]
    z = z.astype(np.float64)
    major = crop(src["major"])
    zmin5 = ndimage.minimum_filter(z, size=5)
    pond = np.zeros((ny, nx), np.int32)
    mak_area = 0.0
    for e in el:
        tg = e.get("tags", {})
        if e["type"] != "way" or tg.get("natural") != "water" or len(e.get("geometry", [])) < 4 or bname(tg):
            continue
        poly = Polygon(xy(e))
        if not poly.is_valid or poly.area <= 0:
            continue
        val = 3 if (tg.get("name") in MAKKASAN or tg.get("name:en") in MAKKASAN) else 2
        m = rasterio.features.rasterize([(poly, 1)], out_shape=(ny, nx), transform=tr).astype(bool) & dom
        pond[m & (pond == 0)] = val
    if not (pond == 3).any():
        raise SystemExit("Bueng Makkasan not found in OSM")
    depth_by, width_by = DEFAULTS["channel_depth_m"], DEFAULTS["channel_width_m"]
    drain = np.zeros((ny, nx), np.float32)
    n_ways = 0
    for e in el:
        tg = e.get("tags", {})
        ww = tg.get("waterway")
        if e["type"] != "way" or ww not in DRAIN_TYPES or bname(tg) or len(e.get("geometry", [])) < 2:
            continue
        ln = LineString(xy(e))
        try:
            w = float(str(tg.get("width", "")).replace("m", "").strip())
        except ValueError:
            w = width_by.get(ww, 5.0)
        geom = ln.buffer(w / 2.0) if w > 1.5 * cell else ln
        m = rasterio.features.rasterize([(geom, 1)], out_shape=(ny, nx), transform=tr, all_touched=True).astype(bool) & dom
        if m.any():
            n_ways += 1
            drain = np.where(m, np.maximum(drain, depth_by.get(ww, 1.5)), drain)
    drain[pond > 0] = 0.0

    # ---- outlets (pump intakes): drain/pond cells within OUTLET_CELLS of a boundary-khlong cell, by nearest khlong
    dist, (ir, ic) = ndimage.distance_transform_edt(bar_k == 0, return_indices=True)
    near_k = bar_k[ir, ic]
    netc = ((drain > 0) | (pond > 0)) & dom
    outlet = np.where(netc & (dist <= OUTLET_CELLS + 1) & (near_k <= 4), near_k, 0).astype(np.int32)
    if [int((outlet == i).sum()) for i in range(1, 5)].count(0):
        raise SystemExit(f"an outlet group has no cells: {[int((outlet == i).sum()) for i in range(1, 5)]}")

    # ---- conditioning: gaps to the outlet-connected network, then breach toward the outlets
    def connected(net):
        lab2, _ = ndimage.label(net)
        keep = np.unique(lab2[outlet > 0]); keep = keep[keep > 0]
        return np.isin(lab2, keep), lab2
    n_links = link_cells = 0
    for _ in range(200):
        net = ((drain > 0) | (pond > 0)) & dom
        conn, lab2 = connected(net)
        dd, (jr, jc) = ndimage.distance_transform_edt(~conn, return_indices=True)
        best = {}
        for r, cc in zip(*np.nonzero(net & ~conn & (dd <= GAP_MAX_CELLS))):
            k = lab2[r, cc]
            if k not in best or dd[r, cc] < best[k][0]:
                best[k] = (dd[r, cc], r, cc)
        if not best:
            break
        for k, (d, r, cc) in best.items():
            tr_, tc_ = jr[r, cc], jc[r, cc]
            while (r, cc) != (tr_, tc_):
                if r != tr_: r += 1 if tr_ > r else -1
                else: cc += 1 if tc_ > cc else -1
                if dom[r, cc] and pond[r, cc] == 0 and drain[r, cc] == 0:
                    drain[r, cc] = GAP_DEPTH_M; link_cells += 1
            n_links += 1
    net = ((drain > 0) | (pond > 0)) & dom
    conn, _ = connected(net)
    bed = z.copy()
    bed = np.where(drain > 0, zmin5 - drain, bed)
    bed = np.where(pond == 2, zmin5 - POND_DEPTH_M, bed)
    mak = pond == 3
    mak_area = float(mak.sum() * cell ** 2)
    mak_dz = MAKKASAN_M3 / mak_area
    bed = np.where(mak, zmin5 - mak_dz, bed)
    _, parent, order = priority_assign(bed, net, np.where(outlet > 0, outlet, 0))
    new = bed.copy()
    isdrain = drain > 0
    for r, cc in reversed(order):
        pr_, pc_ = parent[r, cc]
        if pr_ < 0:
            continue
        s = max(new[r, cc], START_M) if isdrain[r, cc] else np.inf
        if isdrain[pr_, pc_] and s < new[pr_, pc_]:
            new[pr_, pc_] = s
    lowered = new < bed - 1e-6
    rep["conditioning"] = {"gap_links": n_links, "gap_link_cells": link_cells, "net_cells": int(net.sum()),
                           "net_cells_connected_to_outlets": int((net & conn).sum()), "breached_cells": int(lowered.sum()),
                           "breach_m_p50_max": [float(np.median((bed - new)[lowered])), float((bed - new)[lowered].max())] if lowered.any() else [0, 0]}
    bed = new

    # ---- station capacities by drained area (priority flood over the whole domain from the outlets)
    area_lab, _, _ = priority_assign(bed, dom, np.where(outlet > 0, outlet, 0))
    drained = np.array([float(((area_lab == i) & dom).sum()) for i in range(1, 5)])
    cap = PUMPS_TOTAL_M3PS * drained / drained.sum()
    rr, cc = np.nonzero(dom)
    kpix = -np.ones((ny, nx), np.int64); kpix[rr, cc] = np.arange(rr.size)
    intake_cell, intake_station = [], []
    for i in range(1, 5):
        k = kpix[outlet == i]; k = k[k >= 0]
        intake_cell.append(np.concatenate([2 * k, 2 * k + 1])); intake_station.append(np.full(2 * k.size, i - 1))
    np.savez(out / "stations.npz", intake_cell=np.concatenate(intake_cell), intake_station=np.concatenate(intake_station),
             capacity_m3ps=cap, start_level_m=np.full(4, START_M), names=np.array([f"{s} outlet ({BOUNDARY[s][0]})" for s in "SENW"]),
             drained_km2=drained * cell ** 2 / 1e6)
    rep["stations"] = {"names": [f"{s} -> {BOUNDARY[s][0]}" for s in "SENW"], "capacity_m3ps": cap.round(2).tolist(),
                       "drained_km2": (drained * cell ** 2 / 1e6).round(2).tolist(), "intake_cells": [int((outlet == i).sum()) for i in range(1, 5)],
                       "start_level_m": START_M, "total_m3ps": PUMPS_TOTAL_M3PS}

    # ---- classes, roughness, people
    channel = net
    cls = np.full((ny, nx), 4, np.int16)
    cls[major == 50] = 2; cls[major == 40] = 3; cls[major == 60] = 5
    cls[channel] = 1
    manning = np.vectorize(lambda k: c["manning_by_wc"].get(int(k), c["manning_by_wc"].get(str(int(k)), 0.04)))(major)
    manning = np.where(channel, c["channel_n"], manning).astype(np.float32)
    people = crop(src["people"]).astype(np.float32)
    rep["classes_km2"] = {CLASS_NAMES[k]: float(((cls == k) & dom).sum() * cell ** 2 / 1e6) for k in CLASS_NAMES}
    rep["people_domain"] = float(people[dom].sum())
    if rep["people_domain"] <= 0:
        raise SystemExit("people = 0 in the domain (lock A18 defect)")
    rep["terrain"] = {"ground_p1_p5_p50_p99_m": [float(np.percentile(z[dom], q)) for q in (1, 5, 50, 99)], "drain_ways": n_ways,
                      "drain_cells": int(((drain > 0) & dom).sum()), "pond_cells": int((pond == 2).sum()),
                      "makkasan_ha": mak_area / 1e4, "makkasan_bed_below_ground_m": mak_dz}
    zb = np.zeros((ny, nx), bool); zf = np.zeros((ny, nx), np.float32)
    np.savez_compressed(out / "static.npz", z_dem=crop(src["z_dem"]).astype(np.float32), z_dtm=z.astype(np.float32),
                        z_bed=np.where(dom, bed, 0.0).astype(np.float32), z_filled=bed.astype(np.float32), major=major,
                        wc_counts=np.asarray(src["wc_counts"])[:, r0:r1, c0:c1], valid=dom, bwater=zb,
                        channel=channel & dom, ctype=zf.astype(np.int8), urban_channel=zb, dyke=zb, domain=dom, core=dom, extent=dom,
                        hand=zf, acc_km2=zf, receiver=zb, cls=cls, manning=manning, people=people, bcount=zf, barea=zf,
                        recon_cells=zb, recon_inv=np.full((ny, nx), np.nan, np.float32), pond=pond, drain_depth=drain,
                        outlet=outlet, grid=json.dumps(g))
    init = np.where(dom & channel & (bed < START_M), START_M, np.nan).astype(np.float32)
    np.save(out / "init_level.npy", init)
    rep["initial"] = {"wet_cells": int(np.isfinite(init).sum()),
                      "volume_m3": float(np.nansum(np.where(np.isfinite(init), init - bed, 0.0)) * cell ** 2)}
    quicklook(out, dom, bed, cls, outlet, pond)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (out / "prepare.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: rep[k] for k in ("domain", "terrain", "conditioning", "stations", "classes_km2", "people_domain", "initial")},
                     indent=1, default=float))


def quicklook(out, dom, bed, cls, outlet, pond):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    im = ax[0].imshow(np.where(dom, bed, np.nan), cmap="terrain", vmin=-3, vmax=4)
    fig.colorbar(im, ax=ax[0], shrink=0.7, label="bed (m MSL)")
    ax[0].contour(pond == 3, levels=[0.5], colors="b", linewidths=0.8)
    ys, xs = np.nonzero(outlet > 0)
    ax[0].scatter(xs, ys, s=2, c=outlet[ys, xs], cmap="Set1")
    ax[0].set_title("X-BKK Din Daeng polder: bed; dots = pump outlets; blue = Bueng Makkasan")
    ax[1].imshow(np.where(dom, cls, np.nan), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    ax[1].set_title("classes (1 water/drain, 2 built-up, 4 vegetated)")
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "quicklook.png", dpi=110)


if __name__ == "__main__":
    main()
