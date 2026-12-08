"""Pumping stations for the Rotterdam X-ROT mesh (6 Nov 2026): writes derived/rotterdam/pumps_<arm>.npz for case/pumps.py.

    PYTHONPATH=case python case/rotterdam_pumps.py

Rules (fixed before any run):
- Stations: IMWA gemalen of HHSK with maximalecapaciteit > 0 (unit not stated in the schema; read as m3/min, the
  usual Dutch unit, consistent with the value ranges; capacity_m3ps = value / 60).
- Boezem stations (MAIN): Schilthuis (U.G. Mr Schilthuis, 1,350) and Abraham Kroes (850): they draw from the boezem
  water cells (split between them by nearest station) and discharge out of the domain (Nieuwe Maas / Hollandse IJssel).
- Polder stations: every other station is assigned to the lowest-level polder within POLDER_SEARCH_M of its location
  (a gemaal sits on the dike and lifts water from the polder side). Stations in the same polder are merged (capacities
  added). Intake = the water (class 1) cells of that polder; start level = the polder target level; outlet = the
  nearest boezem water cell, or out of the domain (-1) if none lies within OUTLET_MAX_M.
- Polders without a mapped station get the median specific capacity (mm/day over the polder area) of the polders that
  have one, so that every polder can drain (stated as an assumption, labelled "assigned").
- Start level of a boezem station = the Schieland boezem level (-0.43 m NAP).
- Only the Schieland boezem proper (water cells at the -0.43 m NAP boezem level) feeds the MAIN stations (fixed 7 Nov
  2026, after the at-rest CPU test showed MAIN drawing the other boezem peilgebieden down to -0.43). Boezem
  peilgebieden at another level (Rotte and smaller boezems, -1.2 to -0.15 m NAP) are treated as polders here: their
  water is lifted by a mapped or assigned station to the nearest -0.43 boezem cell.
Arms: on = as above; W = MAIN capacities x 2 (stylised); outage = MAIN stations off from OUTAGE_H[0] to OUTAGE_H[1]
model hours (factor schedule), all other stations running.

Pump curves and stop rule (added 7 Nov 2026, Udit: "we use the standard characteristic operation curves"):
- Every station has the standard parabolic curve of case/pumps.py. Rated point = its capacity at its design lift Hr;
  shut-off head H0 = SHUTOFF_X x Hr (generic, declared; station curves are not public). Hr is at least MIN_LIFT_M.
- Polder stations: Hr = boezem level - polder target level. Receiving level = the outlet boezem cell's water level, or
  for an outlet out of the domain the constant boezem level.
- MAIN stations: Hr = mean high water of the Nieuwe Maas at Parksluis in 2011 - boezem level. A boezem pump is sized
  to discharge at high tide, so the design lift is taken at MHW (mean of the daily maxima), not at the mean level,
  which would put the shut-off head below ordinary high tides. Receiving level = the measured Parksluis level
  (Rijkswaterstaat DDL, WATHTE, 10 min, m NAP, file inputs/rotterdam/waterlevel/parksluis_2011.json), linear in time.
- Stop rule (maalstop): a polder station whose outlet is a boezem cell stops while that cell's water level is above
  boezem level + STOP_ABOVE_M and resumes at or below it. Stations discharging out of the domain and MAIN stations have
  no stop level.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402

MAIN = {"Schilthuis, U.G. Mr": "Schilthuis", "Abraham Kroes": "Abraham Kroes"}
POLDER_SEARCH_M = 150.0
OUTLET_MAX_M = 2000.0
BOEZEM_LEVEL_M = -0.43
W_FACTOR = 2.0
SHUTOFF_X = 1.5
MIN_LIFT_M = 0.3
STOP_ABOVE_M = 0.20
T0_UTC = "2011-07-13T12:00:00+00:00"          # model t = 0 (case/radar_rain_rotterdam.py T0)
RUN_H = 48.0
OUTAGE_H = (21.0, 33.0)          # 14 Jul 2011 09:00-21:00 UTC: the 12 wettest hours of the storm (model t0 = 13 Jul 12:00 UTC)


def parksluis_series(path):
    """Rijkswaterstaat DDL WATHTE (cm NAP) at Parksluis: the 10-minute series (the file also holds an hourly series,
    not used); returns (unix seconds, m NAP), sorted, fill values (|v| >= 900 cm) dropped."""
    d = json.loads(Path(path).read_text())
    t, v = [], []
    for r in d:
        for w in r.get("WaarnemingenLijst", []):
            m = w["MetingenLijst"]
            if len(m) > 1 and (datetime.fromisoformat(m[1]["Tijdstip"]) - datetime.fromisoformat(m[0]["Tijdstip"])).seconds != 600:
                continue
            for x in m:
                val = x["Meetwaarde"].get("Waarde_Numeriek")
                if val is not None and abs(val) < 900:
                    t.append(datetime.fromisoformat(x["Tijdstip"]).timestamp()); v.append(val / 100.0)
    t, v = np.array(t), np.array(v)
    t, i = np.unique(t, return_index=True)
    return t, v[i]


def main():
    from shapely import STRtree, points
    from shapely.geometry import Point, shape
    c = load_city("rotterdam")
    d = derived(c)
    st = np.load(d / "static.npz")
    g = json.loads(str(st["grid"]))
    dom, cls, pid, boz = st["domain"], st["cls"], st["polder_id"], st["boezem"]
    tgt = st["target_level"]
    rr, cc = np.nonzero(dom)                       # case/mesh.py order: pixel k -> triangles 2k, 2k+1
    pix_of = -np.ones(dom.shape, np.int64)
    pix_of[rr, cc] = np.arange(rr.size)
    xc = g["x0"] + (cc + 0.5) * g["cell"]
    yc = g["y1"] - (rr + 0.5) * g["cell"]
    water = cls[rr, cc] == 1
    bz = boz[rr, cc] & water & (np.abs(tgt[rr, cc] - BOEZEM_LEVEL_M) < 1e-3)      # the -0.43 Schieland boezem only
    pg = json.loads((d / "peilgebieden.json").read_text())
    lay = json.loads((inputs(c, "peilgebieden") / "zh_water_leggers_layer0_off0.geojson").read_text())
    geoms = {f["properties"]["Code"]: shape(f["geometry"]) for f in lay["features"] if f["properties"]["Waterschap"] == "HHSK"}
    gm = json.loads((inputs(c, "gemalen") / "imwa_gemaal.geojson").read_text())
    stations = []
    for f in gm["features"]:
        p = f["properties"]
        cap = p.get("maximalecapaciteit") or 0.0
        if "Schieland" not in str(p.get("waterbeheerder")) or cap <= 0:
            continue
        stations.append({"name": p.get("naam") or p.get("code"), "cap_m3ps": float(cap) / 60.0, "pt": shape(f["geometry"])})
    main_st = [s for s in stations if s["name"] in MAIN]
    pol_st = [s for s in stations if s["name"] not in MAIN]
    # polder stations -> lowest polder (non-boezem peilgebied in the domain) within POLDER_SEARCH_M
    polders = {q["id"]: q for q in pg if not q["boezem"] or abs(q["level_m_nap"] - BOEZEM_LEVEL_M) >= 1e-3}
    by_polder, unmapped = {}, []
    for s in pol_st:
        near = [q for q in polders.values() if geoms[q["code"]].distance(s["pt"]) <= POLDER_SEARCH_M]
        if not near:
            unmapped.append(s["name"])
            continue
        q = min(near, key=lambda q: q["level_m_nap"])
        by_polder.setdefault(q["id"], []).append(s)
    bz_idx = np.flatnonzero(bz)
    tree = STRtree(points(np.column_stack([xc[bz_idx], yc[bz_idx]])))
    intake_cell, intake_station, start, cap, outlet, names, kind = [], [], [], [], [], [], []
    spec = []
    for q_id, ss in by_polder.items():
        a_km2 = polders[q_id]["area_km2"]
        spec.append(sum(s["cap_m3ps"] for s in ss) * 86400.0 / (a_km2 * 1e6) * 1000.0)   # mm/day
    spec_med = float(np.median(spec))
    k = 0
    for q_id, q in polders.items():
        cells = np.flatnonzero((pid[rr, cc] == q_id) & water)
        if cells.size == 0:
            continue
        if q_id in by_polder:
            cap_q, nm, kd = sum(s["cap_m3ps"] for s in by_polder[q_id]), "+".join(s["name"] for s in by_polder[q_id]), "mapped"
            loc = by_polder[q_id][0]["pt"]
        else:
            cap_q, nm, kd = spec_med / 1000.0 * q["area_km2"] * 1e6 / 86400.0, f"assigned:{q['code']}", "assigned"
            loc = Point(float(xc[cells].mean()), float(yc[cells].mean()))
        j = int(tree.query_nearest(loc, all_matches=False)[0]) if bz_idx.size else -1
        dist = float(np.hypot(xc[bz_idx[j]] - loc.x, yc[bz_idx[j]] - loc.y)) if j >= 0 else np.inf
        out = 2 * int(bz_idx[j]) if dist <= OUTLET_MAX_M else -1
        tri = np.concatenate([2 * cells, 2 * cells + 1])
        intake_cell += tri.tolist(); intake_station += [k] * tri.size
        start.append(q["level_m_nap"]); cap.append(cap_q); outlet.append(out); names.append(nm); kind.append(kd)
        k += 1
    # main (boezem) stations: boezem water cells split by nearest station
    mxy = np.array([[s["pt"].x, s["pt"].y] for s in main_st])
    near = np.argmin(np.hypot(xc[bz_idx, None] - mxy[None, :, 0], yc[bz_idx, None] - mxy[None, :, 1]), axis=1)
    main_ids = []
    for m, s in enumerate(main_st):
        cells = bz_idx[near == m]
        tri = np.concatenate([2 * cells, 2 * cells + 1])
        intake_cell += tri.tolist(); intake_station += [k] * tri.size
        start.append(BOEZEM_LEVEL_M); cap.append(s["cap_m3ps"]); outlet.append(-1); names.append(MAIN[s["name"]])
        kind.append("main"); main_ids.append(k)
        k += 1
    # outlets of polder stations must not be inside a main intake? allowed: polder -> boezem cell (in a main intake set)
    start_a, out_a = np.array(start), np.array(outlet, np.int64)
    is_main = np.isin(np.arange(len(start)), main_ids)
    tw, lw = parksluis_series(inputs(c, "waterlevel") / "parksluis_2011.json")
    mhw = float(np.mean([lw[(tw >= d0) & (tw < d0 + 86400.0)].max() for d0 in np.arange(tw.min() // 86400 * 86400, tw.max(), 86400.0)
                         if np.any((tw >= d0) & (tw < d0 + 86400.0))]))
    hr = np.where(is_main, mhw - BOEZEM_LEVEL_M, BOEZEM_LEVEL_M - start_a)
    hr_raw = hr.copy()
    hr = np.maximum(hr, MIN_LIFT_M)
    t0 = datetime.fromisoformat(T0_UTC).timestamp()
    ts = np.arange(-3600.0, RUN_H * 3600.0 + 3601.0, 600.0)                  # model seconds, 10 min
    riv = np.interp(ts + t0, tw, lw)
    out_m = np.where(is_main[None, :], riv[:, None], BOEZEM_LEVEL_M)
    stop = np.where(~is_main & (out_a >= 0), BOEZEM_LEVEL_M + STOP_ABOVE_M, np.nan)
    base = dict(intake_cell=np.array(intake_cell, np.int64), intake_station=np.array(intake_station, np.int64),
                start_level_m=start_a, outlet_cell=out_a, names=np.array(names),
                rated_head_m=hr, shutoff_head_m=SHUTOFF_X * hr, outside_t_s=ts, outside_m=out_m, stop_level_m=stop)
    cap = np.array(cap)
    capW = cap.copy(); capW[main_ids] *= W_FACTOR
    ns = cap.size
    fac = np.ones((3, ns)); fac[1, main_ids] = 0.0
    sched = dict(factor_t_s=np.array([0.0, OUTAGE_H[0] * 3600.0, OUTAGE_H[1] * 3600.0]), factor_m=fac)
    files = {"pumps_on.npz": dict(base, capacity_m3ps=cap), "pumps_W_on.npz": dict(base, capacity_m3ps=capW),
             "pumps_outage.npz": dict(base, capacity_m3ps=cap, **sched),
             "pumps_W_outage.npz": dict(base, capacity_m3ps=capW, **sched)}
    for fn, v in files.items():
        np.savez(d / fn, **v)
    info = {"rules": __doc__.split("\n\n")[2], "stations": ns, "main": [names[i] for i in main_ids],
            "main_capacity_m3ps": [float(cap[i]) for i in main_ids],
            "polder_stations_mapped": int(sum(1 for x in kind if x == "mapped")),
            "polder_stations_assigned": int(sum(1 for x in kind if x == "assigned")),
            "gemalen_unmapped": unmapped, "assigned_specific_capacity_mm_day": spec_med,
            "mapped_specific_capacity_mm_day_p10_p50_p90": [float(np.percentile(spec, q)) for q in (10, 50, 90)],
            "polder_capacity_m3ps": float(cap[[i for i in range(ns) if kind[i] != "main"]].sum()),
            "polder_outlets_out_of_domain": int(sum(1 for i in range(ns) if kind[i] != "main" and outlet[i] < 0)),
            "boezem_water_cells": int(bz_idx.size), "outage_hours": OUTAGE_H, "W_factor": W_FACTOR,
            "curve": {"shutoff_x": SHUTOFF_X, "min_lift_m": MIN_LIFT_M, "parksluis_2011_mhw_m_nap": mhw,
                      "parksluis_run_window_min_max_m_nap": [float(riv.min()), float(riv.max())],
                      "main_design_lift_m": [float(hr[i]) for i in main_ids],
                      "polder_design_lift_m_p10_p50_p90": [float(np.percentile(hr[~is_main], q)) for q in (10, 50, 90)],
                      "polder_stations_at_min_lift": int(((hr_raw < MIN_LIFT_M) & ~is_main).sum())},
            "stop_rule": {"above_boezem_m": STOP_ABOVE_M, "stop_level_m_nap": BOEZEM_LEVEL_M + STOP_ABOVE_M,
                          "stations_with_stop": int(np.isfinite(stop).sum())},
            "files": list(files)}
    (d / "pumps.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1)[:2500])


if __name__ == "__main__":
    main()
