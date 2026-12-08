"""X-JKT track B: the January 2013 Jakarta flood on the Pluit v2 build (7 Nov 2026, Claude lab_research; lock A27).

    PYTHONPATH=case python case/jakarta_2013.py          # writes into derived/jakarta_pluit/

Rules (fixed here, before any run; sources in inputs/jakarta/event2013_2026-11/README_jan2013_research.md):
- Window: 16 Jan 2013 00:00 UTC (07:00 WIB) to 19 Jan 2013 00:00 UTC, 72 h. Antecedent rain of 14-15 Jan is not
  represented (the build's initial state: water cells at the pump start level, land dry), as for ev20200101.
- Rain: IMERG Final V07 half-hourly, areal mean with the domain-pixel weights of case/jakarta_rain.py, times ONE factor
  = sum of NOAA GSOD daily totals / sum of IMERG at their 0.1-deg cells, over every station-day in 15-17 Jan with a
  value covering >= 18 h (GSOD PRCP attribute C or D) (GSOD days are UTC days; 16 Jan is missing at Kemayoran and Soekarno-Hatta, so it is not used anywhere):
  Kemayoran 96745, Tanjung Priok 96741, Soekarno-Hatta 96749 (inputs/jakarta/gsod_2026-11/). Same idea as lock A20.
- Breach (West Flood Canal / Kanal Banjir Barat at Jl. Latuharhary): 30 m3/s (BNPB estimate, into Kali Cideng) from
  17 Jan 03:00 UTC (10:00 WIB, breach formed) to 18 Jan 22:00 UTC (05:00 WIB 19 Jan, closure "night of 18 Jan or
  morning of 19 Jan"), ramped linearly over 1 h at both ends. Cells: domain cells within BREACH_RADIUS_M of the point
  on the boundary-canal way nearest to OSM "Jalan Latuharhari SH" (OSM spelling) (case/point_sources.py).
- Pumps: the v2 Pluit stations (case/jakarta_pumps.py) unchanged, except the outside level: no tide record exists for
  Jan 2013 (IOC koli starts 2014), so it is the constant 2020 MHW anomaly (+0.46 m; pumps.json). Benign: pumps on.
  Adverse (as happened): both stations off from 17 Jan 00:00 UTC (07:00 WIB; the east house was in maintenance, the
  central house flooded early and the west house lost power and fuel) to the end of the run (3 of 7 pumps restarted
  only on 21 Jan). W: capacities x 2 (as v2).
Writes: events/ev20130116.json, ev20130116raw.json, imerg_ev20130116_hh.csv, pumps_2013_{on,out,W_on,W_out}.npz,
breach_2013.npz, breach_2013_off.npz is not written (the no-breach sensitivity simply omits --point-sources), j2013.json.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402
from prepare_jakarta import BOUNDARY_NAMES, osm_elements  # noqa: E402

T0 = datetime(2013, 1, 16, 0, 0, tzinfo=timezone.utc)
RUN_H = 72.0
GSOD = {"96745": "Kemayoran (Jakarta Observatory)", "96741": "Tanjung Priok", "96749": "Soekarno-Hatta"}
GSOD_DAYS = ("2013-01-15", "2013-01-16", "2013-01-17")
BREACH_Q = 30.0
BREACH_ON = datetime(2013, 1, 17, 3, 0, tzinfo=timezone.utc)
BREACH_OFF = datetime(2013, 1, 18, 22, 0, tzinfo=timezone.utc)
BREACH_RADIUS_M = 60.0
PUMPS_OFF = datetime(2013, 1, 17, 0, 0, tzinfo=timezone.utc)
W_FACTOR = 2.0


def h_of(d):
    return (d - T0).total_seconds() / 3600.0


def main():
    from pyproj import Transformer
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points
    c = load_city("jakarta_pluit")
    out = derived(c)
    st = np.load(out / "static.npz")
    g = json.loads(str(st["grid"]))
    dom = st["domain"]
    rr, cc = np.nonzero(dom)
    x = g["x0"] + (cc + 0.5) * g["cell"]
    y = g["y1"] - (rr + 0.5) * g["cell"]
    to_ll = Transformer.from_crs(g["crs"], 4326, always_xy=True)
    to_xy = Transformer.from_crs(4326, g["crs"], always_xy=True)
    lon, lat = to_ll.transform(x, y)
    rep = {"rules": __doc__.split("\n\n")[1]}

    # ---- rain
    f = next(inputs(c, "imerg_hh").glob("imerg_final_hh_2013-01-14_2013-01-19.csv"))
    rows = list(csv.reader(open(f)))
    cols = rows[0][1:]
    centres = np.array([[float(v) for v in k.split("_")] for k in cols])
    ci = np.argmin((lon[:, None] - centres[None, :, 0]) ** 2 + (lat[:, None] - centres[None, :, 1]) ** 2, axis=1)
    w = np.bincount(ci, minlength=len(cols)).astype(float)
    w /= w.sum()
    recs = {r[0]: np.array(r[1:], float) for r in rows[1:]}
    g_sum = i_sum = 0.0
    used = []
    for sid, name in GSOD.items():
        gs = {r["DATE"]: r for r in csv.DictReader(open(next(inputs(c, "gsod_2026-11").glob(f"{sid}*_2013.csv"))))}
        k = int(np.argmin((centres[:, 0] - float(gs[GSOD_DAYS[0]]["LONGITUDE"])) ** 2 +
                          (centres[:, 1] - float(gs[GSOD_DAYS[0]]["LATITUDE"])) ** 2))
        for d in GSOD_DAYS:
            p = gs.get(d, {}).get("PRCP", "99.99").strip()
            if p == "99.99" or gs[d]["PRCP_ATTRIBUTES"].strip() not in ("C", "D"):
                continue                                         # only days with >= 18 h of synoptic reports
            gmm = float(p) * 25.4
            imm = sum(v[k] for t, v in recs.items() if t.startswith(d)) * 0.5
            g_sum += gmm
            i_sum += imm
            used.append({"station": f"{sid} {name}", "day_utc": d, "gsod_mm": round(gmm, 1), "imerg_cell": cols[k],
                         "imerg_mm": round(imm, 1), "attr": gs[d]["PRCP_ATTRIBUTES"].strip()})
    factor = float(g_sum / i_sum)
    rep["rain"] = {"factor": factor, "station_days": used}
    ser = sorted((datetime.strptime(t, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc), float(np.dot(w, v)))
                 for t, v in recs.items())
    ser = [(s, v) for s, v in ser if T0 <= s < T0 + timedelta(hours=RUN_H)]
    t_s = np.array([(s - T0).total_seconds() for s, _ in ser])
    if t_s[0] != 0 or np.any(np.diff(t_s) != 1800.0) or t_s.size != int(RUN_H * 2):
        raise SystemExit("IMERG gaps in the 2013 window")
    mmh = np.array([v for _, v in ser])
    hourly = (mmh * 0.5).reshape(-1, 2).sum(1)
    with open(out / "imerg_ev20130116_hh.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["start_utc", "areal_mean_mm_h_unscaled", f"scaled_mm_h_x{factor:.3f}"])
        for s, v in ser:
            wr.writerow([s.isoformat(), f"{v:.4f}", f"{v * factor:.4f}"])
    wts = {cols[k]: round(float(w[k]), 4) for k in np.flatnonzero(w)}
    for name, fac in (("ev20130116", factor), ("ev20130116raw", 1.0)):
        ev = {"event": name, "window_utc": [T0.isoformat(), (T0 + timedelta(hours=RUN_H)).isoformat()],
              "imerg": f"IMERG Final V07 half-hourly, areal mean of {len(wts)} 0.1-deg cells weighted by domain pixels",
              "imerg_cell_weights": wts,
              "scaling": {"scaled": bool(fac != 1.0), "factor": float(fac),
                          "rule": "lock A27: sum of NOAA GSOD station-day totals / sum of IMERG at their cells, 15-17 Jan 2013"
                          if fac != 1.0 else "unscaled (sensitivity)"},
              "checks": [], "depth_mm": float((mmh * fac * 0.5).sum()), "peak_mm_h": float(hourly.max() * fac),
              "peak_hour_start_utc": (T0 + timedelta(hours=int(hourly.argmax()))).isoformat(),
              "run_hours": RUN_H, "block_start_s": t_s.tolist(), "block_end_s": (t_s + 1800.0).tolist(),
              "mm_h": (mmh * fac).tolist()}
        (out / "events" / f"{name}.json").write_text(json.dumps(ev))
        rep[name] = {k: ev[k] for k in ("depth_mm", "peak_mm_h", "peak_hour_start_utc")}

    # ---- breach point source
    el = osm_elements(c)
    canal = [LineString(list(zip(*to_xy.transform([p["lon"] for p in e["geometry"]], [p["lat"] for p in e["geometry"]]))))
             for e in el if e["type"] == "way" and e.get("tags", {}).get("name") == BOUNDARY_NAMES[0] and len(e.get("geometry", [])) > 1]
    roads = json.loads(next(inputs(c, "osm_roads_2026-11").glob("*.json")).read_text())["elements"]
    lat_ways = [LineString(list(zip(*to_xy.transform([p["lon"] for p in e["geometry"]], [p["lat"] for p in e["geometry"]]))))
                for e in roads if e["type"] == "way" and "latuhar" in e.get("tags", {}).get("name", "").lower()
                and len(e.get("geometry", [])) > 1]
    if not lat_ways:
        raise SystemExit("Jalan Latuharhary not found in OSM roads")
    best = None
    for cw in canal:
        for rw in lat_ways:
            d = cw.distance(rw)
            if best is None or d < best[0]:
                best = (d, nearest_points(cw, rw)[0])
    bp = best[1]
    k_pix = np.flatnonzero(np.hypot(x - bp.x, y - bp.y) <= BREACH_RADIUS_M)
    if k_pix.size == 0:
        raise SystemExit("no domain cell within the breach radius")
    cells = np.concatenate([2 * k_pix, 2 * k_pix + 1])                 # case/mesh.py: pixel k -> triangles 2k, 2k+1
    on_h, off_h = h_of(BREACH_ON), h_of(BREACH_OFF)
    tq = np.array([on_h, on_h + 1.0, off_h - 1.0, off_h]) * 3600.0
    np.savez(out / "breach_2013.npz", cell=cells, source=np.zeros(cells.size, np.int64), t_s=tq,
             q_m3ps=np.array([[0.0], [BREACH_Q], [BREACH_Q], [0.0]]),
             names=np.array(["KBB breach Latuharhary 17-19 Jan 2013 (30 m3/s, BNPB)"]))
    blon, blat = to_ll.transform(bp.x, bp.y)
    rep["breach"] = {"point_ll": [blon, blat], "canal_to_road_m": best[0], "pixels": int(k_pix.size),
                     "model_h": [on_h, off_h], "q_m3ps": BREACH_Q, "volume_m3": float(np.trapezoid([0, BREACH_Q, BREACH_Q, 0], tq))}

    # ---- pumps (v2 stations, constant outside level, 2013 outage)
    base = dict(np.load(out / "pumps_on.npz"))
    mhw = json.loads((out / "pumps.json").read_text())["koli"]["mhw_anomaly_m"]
    base["outside_t_s"] = np.array([-7200.0, (RUN_H + 2.0) * 3600.0])
    base["outside_m"] = np.full((2, 2), mhw)
    for k in ("factor_t_s", "factor_m"):
        base.pop(k, None)
    cap = base["capacity_m3ps"].copy()
    sched = dict(factor_t_s=np.array([h_of(PUMPS_OFF) * 3600.0]), factor_m=np.array([[0.0, 0.0]]))
    for name, extra in {"on": dict(capacity_m3ps=cap), "W_on": dict(capacity_m3ps=cap * W_FACTOR),
                        "out": dict(capacity_m3ps=cap, **sched), "W_out": dict(capacity_m3ps=cap * W_FACTOR, **sched)}.items():
        np.savez(out / f"pumps_2013_{name}.npz", **{**base, **extra})
    rep["pumps"] = {"outside_level_m": mhw, "off_from_model_h": h_of(PUMPS_OFF), "W_factor": W_FACTOR}
    (out / "j2013.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k != "rules"}, indent=1, default=float))


if __name__ == "__main__":
    main()
