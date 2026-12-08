"""Build every scenario-independent layer of a city on its 30 m grid and save derived/<city>/static.npz + prepare.json.

    ~/miniconda3/envs/hec-hydrology/bin/python case/prepare.py dhaka [--no-exposure]

Order: grid -> DEM, WorldCover -> OSM -> boundary water (rivers or sea) -> DSM->DTM -> channel burn ->
priority-flood routing, accumulation, HAND -> domain -> receivers and classes -> exposure -> wall edges flag (urban
reaches) -> quick-look PNG. Every rule is in the module docstrings; every number goes to prepare.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import channels as chn  # noqa: E402
import domain as dmn  # noqa: E402
import exposure as exq  # noqa: E402
import hydro  # noqa: E402
import receivers as rcv  # noqa: E402
import terrain as ter  # noqa: E402
from common import CLASS_NAMES, city_grid, derived, load_city, osm_features  # noqa: E402


def extra_dyke_roads(c, xd):
    """OSM road ways (an extra Overpass file) whose name is in xd['names'], within xd['bbox_ll']: treated like OSM
    dykes (kept out of the DSM->DTM lowering; DEM visibility reported). No crest is imposed: the wall is what the DEM
    shows."""
    import shapely
    from common import REPO, to_utm

    t = to_utm(c)
    lo0, la0, lo1, la1 = xd["bbox_ll"]
    out = []
    for e in json.loads((REPO / xd["file"]).read_text())["elements"]:
        if e.get("tags", {}).get("name") not in xd["names"] or "geometry" not in e:
            continue
        pts = [(p["lon"], p["lat"]) for p in e["geometry"] if lo0 <= p["lon"] <= lo1 and la0 <= p["lat"] <= la1]
        if len(pts) < 2:
            continue
        x, y = t.transform([q[0] for q in pts], [q[1] for q in pts])
        out.append({"id": e["id"], "name": f"{xd['name']}: {e['tags']['name']}", "geom": shapely.LineString(np.column_stack([x, y]))})
    return out


def sea_mask(g, wc_counts, valid):
    """Coastal cities: sea = WorldCover water (majority) components touching the window edge, larger than 5 km2."""
    from scipy import ndimage

    w = (ter.wc_frac(wc_counts, 80) >= 0.5) | ~valid
    lab, n = ndimage.label(w)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = [k for k in edge if k > 0 and size[k] * g.cell ** 2 > 5e6]
    return np.isin(lab, keep) & valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city")
    ap.add_argument("--no-exposure", action="store_true")
    ap.add_argument("--variant", default="", help="variant tag, e.g. _EXP-rec28: writes static<variant>.npz")
    ap.add_argument("--receiver-max-km2", type=float, default=None, help="variant: receiver area cap")
    ap.add_argument("--receiver-mode", default=None, choices=["generic", "designated"], help="override the config")
    ap.add_argument("--dem", default=None, choices=["copernicus", "fabdem", "nasadem", "3dep", "ahn4"],
                    help="DEM sensitivity: source (FABDEM and 3DEP are bare earth: DSM->DTM step switched off); use with --variant")
    ap.add_argument("--lidar-thalweg", action="store_true", help="with --dem 3dep: channel bed = min(burn, lidar cell minimum)")
    a = ap.parse_args()
    t0 = time.time()
    c = load_city(a.city)
    if a.dem:
        c["dem_source"] = a.dem
        if a.dem in ("fabdem", "3dep", "ahn4"):
            c["dsm_to_dtm"] = {**c["dsm_to_dtm"], "enable": False}
    if a.receiver_max_km2:
        c["receiver"]["max_area_km2"] = a.receiver_max_km2
    if a.receiver_mode:
        c["receiver"]["mode"] = a.receiver_mode
    out = derived(c)
    g = city_grid(c)
    rep = {"city": c["name"], "grid": g.to_dict(), "grid_pixels": g.nx * g.ny,
           "dem_source": c.get("dem_source", "copernicus"), "dsm_to_dtm_enabled": c["dsm_to_dtm"].get("enable", True)}
    print(f"grid {g.nx} x {g.ny}", flush=True)

    z_dem = ter.load_dem(c, g)
    wc_counts, major = ter.load_worldcover(c, g)
    valid = np.isfinite(z_dem) & (major > 0)
    rep["dem"] = {"min": float(np.nanmin(z_dem)), "p5_p50_p95": [float(np.nanpercentile(z_dem, q)) for q in (5, 50, 95)]}
    osm = osm_features(c)
    for xd in c.get("extra_dyke_roads", []):           # cited real walls that run on roads (e.g. Bangkok King's Dike)
        osm["dykes"] += extra_dyke_roads(c, xd)
    rep["osm"] = {"waterways": len(osm["ways"]), "water_polygons": len(osm["polys"]), "dykes": len(osm["dykes"])}
    print(f"osm {rep['osm']}  t={time.time()-t0:.0f}s", flush=True)

    if c["boundary"]["type"] in ("none", "nested"):     # inland, no river/sea boundary (e.g. Gurugram); nested window
        bwater = np.zeros((g.ny, g.nx), bool)
        rep["boundary_water"] = {"type": "none"}
    elif c["boundary"]["type"] == "river_stage":
        bwater, rep["boundary_water"] = chn.boundary_rivers(c, g, osm, wc_counts)
    else:
        bwater = sea_mask(g, wc_counts, valid)
        rep["boundary_water"] = {"type": "sea", "sea_cells": int(bwater.sum())}
        if c["boundary"].get("rivers"):                  # named rivers joined to the sea (e.g. tidal estuary)
            riv, rinfo = chn.boundary_rivers(c, g, osm, wc_counts)
            bwater |= riv
            rep["boundary_water"].update({"rivers": rinfo, "cells": int(bwater.sum())})
    dyke = chn._raster([d["geom"] for d in osm["dykes"]], g).astype(bool)
    from scipy import ndimage
    dyke_zone = ndimage.binary_dilation(dyke, iterations=1)
    rep["embankments_dem"] = ter.embankment_report(z_dem, g, osm["dykes"])

    z_dtm, rep["dsm_to_dtm"] = ter.dsm_to_dtm(z_dem, major, dyke_zone | (major == 80) | bwater, c["dsm_to_dtm"])
    lines = chn.channel_lines(c, osm)
    z_bed, channel, ctype, ctypes, rep["channels"] = chn.burn(c, g, z_dtm, lines, bwater, dyke_zone, valid)
    if c.get("dem_source") == "3dep" and a.lidar_thalweg:
        # channel cells: the deeper of the generic burn and the lidar cell minimum (thalweg); 29 Oct, Houston
        zmin = ter.load_dem_min(c, g)
        ok = channel & np.isfinite(zmin)
        before = z_bed[ok].copy()
        z_bed[ok] = np.minimum(z_bed[ok], zmin[ok])
        rep["lidar_thalweg"] = {"channel_cells": int(ok.sum()), "lowered_cells": int((z_bed[ok] < before).sum()),
                                "lowering_m_p50_p90": [float(np.percentile(before - z_bed[ok], q)) for q in (50, 90)]}
    print(f"channels {rep['channels']['cells']} cells  t={time.time()-t0:.0f}s", flush=True)

    zf, down, order = hydro.priority_flood(np.where(valid, z_bed, np.nan), bwater, valid)
    acc = hydro.accumulation(down, order, np.full(z_bed.shape, g.cell ** 2)) / 1e6
    drain = channel | ndimage.binary_dilation(bwater) & ~bwater | (acc >= c["hand_drain_km2"]) | bwater
    hand = hydro.hand(np.where(valid, z_bed, 0.0), down, order, drain)
    print(f"routing done  t={time.time()-t0:.0f}s", flush=True)

    desig = None
    if c["receiver"].get("mode", "generic") == "designated":
        desig, rep["receiver_designated"] = rcv.designated_mask(c, g)
    if c.get("domain_box"):                             # nested validation window: the whole valid box
        dom = core = ext = valid & ~bwater
        dens = dmn.urban_density(wc_counts, g, c["urban"]["window_m"])
        rep["domain"] = {"rule": "domain_box", "cells": int(dom.sum()), "domain_km2": float(dom.sum() * g.cell ** 2 / 1e6),
                         "triangles": int(2 * dom.sum())}
    elif c.get("domain_outlets"):
        dom, rep["domain"] = dmn.outlet_domain(c, g, bwater, down, order, valid, acc, desig)
        dens = dmn.urban_density(wc_counts, g, c["urban"]["window_m"])
        core = ext = dom
    else:
        dom, core, ext, dens, rep["domain"] = dmn.build(c, g, wc_counts, bwater, down, order, valid, desig)
    print(f"domain {rep['domain']}", flush=True)
    lakes = None
    if c["receiver"].get("water_bodies"):
        lakes, rep["receiver_water_bodies"] = rcv.water_bodies(c, g, osm, dom, bwater)
    rec, cls, rep["receiver"] = rcv.build(c, g, major, wc_counts, hand, channel, bwater, dom, lakes, desig)
    recon_cells = np.zeros(z_bed.shape, bool)
    recon_inv = np.full(z_bed.shape, np.nan, np.float32)
    if c.get("reconnect"):
        import reconnect as rcn
        recon_cells, recon_inv, rep["reconnect"] = rcn.build(c, g, z_bed, rec, dom, down, channel)
    area = g.cell ** 2
    rep["classes_km2"] = {CLASS_NAMES[k]: float((cls == k).sum() * area / 1e6) for k in CLASS_NAMES}
    rep["worldcover_in_domain_km2"] = {int(k): float(((major == k) & dom).sum() * area / 1e6) for k in np.unique(major[dom])}

    # urban channel reaches (walled in S2): channel cells where the built-up share over urban_window_m >= the threshold
    w = c["wall"]
    dens_w = dmn.urban_density(wc_counts, g, w["urban_window_m"])
    urban_ch = channel & dom & (dens_w >= w["urban_builtup_frac"])
    rep["urban_channel"] = {"cells": int(urban_ch.sum()), "of_channel_cells_in_domain": int((channel & dom).sum()),
                            "rule": f"channel cells with built-up share >= {w['urban_builtup_frac']} over "
                                    f"{w['urban_window_m']:.0f} m"}
    if a.no_exposure:
        people = bcount = barea = np.zeros(z_bed.shape)
    else:
        people = exq.people(c, g)
        bcount, barea = exq.buildings(c, g)
    rep["exposure_domain"] = {"people": float(people[dom].sum()), "buildings": int(bcount[dom].sum()),
                              "building_footprint_km2": float(barea[dom].sum() / 1e6)}
    manning = np.vectorize(lambda k: c["manning_by_wc"].get(int(k), c["manning_by_wc"].get(str(int(k)), 0.04)))(major)
    manning = np.where(channel, c["channel_n"], manning).astype(np.float32)
    np.savez_compressed(out / f"static{a.variant}.npz", z_dem=z_dem, z_dtm=z_dtm, z_bed=z_bed, z_filled=zf.astype(np.float32),
                        major=major, wc_counts=wc_counts, valid=valid, bwater=bwater, channel=channel, ctype=ctype,
                        urban_channel=urban_ch, dyke=dyke, domain=dom, core=core, extent=ext, hand=hand.astype(np.float32),
                        acc_km2=acc.astype(np.float32), receiver=rec, cls=cls, manning=manning,
                        people=people.astype(np.float32), bcount=bcount.astype(np.float32), barea=barea.astype(np.float32),
                        recon_cells=recon_cells, recon_inv=recon_inv,
                        grid=json.dumps(g.to_dict()))
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (out / f"prepare{a.variant}.json").write_text(json.dumps(rep, indent=1, default=float))
    if not a.variant:
        quicklook(c, g, out, z_bed, cls, bwater, channel, urban_ch, dom, rep)
    print(json.dumps({k: rep[k] for k in ("domain", "classes_km2", "receiver", "channels")}, indent=1, default=float)[:4000])


def quicklook(c, g, out, z, cls, bwater, channel, urban_ch, dom, rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ext = [g.x0 / 1e3, (g.x0 + g.nx * g.cell) / 1e3, (g.y1 - g.ny * g.cell) / 1e3, g.y1 / 1e3]
    fig, ax = plt.subplots(1, 2, figsize=(14, 8), constrained_layout=True)
    zz = np.where(dom, z, np.nan)
    im = ax[0].imshow(zz, extent=ext, cmap="terrain", vmin=np.nanpercentile(zz, 2), vmax=np.nanpercentile(zz, 98))
    ax[0].imshow(np.where(bwater, 1, np.nan), extent=ext, cmap=ListedColormap(["#1f4e9c"]))
    plt.colorbar(im, ax=ax[0], shrink=0.6, label="bed (m, EGM2008)")
    ax[0].set_title(f"{c['name']}: burned DTM in domain, boundary water (blue)")
    cols = ["#2ca25f", "#6baed6", "#d95f0e", "#fee391", "#a1d99b", "#d9d9d9"]
    k = np.where(dom, cls, np.nan).astype(float)
    ax[1].imshow(k, extent=ext, cmap=ListedColormap(cols), vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax[1].imshow(np.where(bwater, 1, np.nan), extent=ext, cmap=ListedColormap(["#1f4e9c"]))
    ax[1].imshow(np.where(urban_ch, 1, np.nan), extent=ext, cmap=ListedColormap(["#e7298a"]), interpolation="nearest")
    from matplotlib.patches import Patch
    hs = [Patch(color=cols[i], label=CLASS_NAMES[i]) for i in range(6)] + [Patch(color="#1f4e9c", label="boundary river"),
                                                                            Patch(color="#e7298a", label="urban channel (walled in S2)")]
    ax[1].legend(handles=hs, loc="lower left", fontsize=7)
    d = rep["domain"]
    ax[1].set_title(f"classes; domain {d['domain_km2']:.0f} km2, {d['triangles']/1e6:.2f} M cells; "
                    f"receiver {rep['receiver']['receiver_km2']:.1f} km2")
    for a_ in ax:
        a_.set_xlabel("UTM E (km)")
        a_.set_ylabel("UTM N (km)")
    fig.savefig(out / "prepare_quicklook.png", dpi=110)


if __name__ == "__main__":
    main()
