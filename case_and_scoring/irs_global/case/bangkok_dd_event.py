"""X-BKK event, pumps, arm A and zone files for the Din Daeng polder (9 Nov 2026, Claude lab_research; lock A35).

    PYTHONPATH=case python case/bangkok_dd_event.py        # after case/prepare_bangkok_dd.py; writes derived/bangkok_dd/

Rules (fixed here, before any run):
- Window: 24 Sep 2026 12:00 ICT (05:00 UTC) + 72 h. Rain = the IMERG Late half-hourly areal mean of derived/bangkok
  events/ev20260925.json (six 0.1-deg cells over the inner east bank), UNscaled (its x4.36 factor removed), then scaled
  per BMA gauge-day (07:00-07:00 ICT, inputs/bangkok/validation/reports_event.txt):
    model h 0-19 (to 07:00 25 Sep): factor 1 (no in-domain gauge reading);
    model h 19-43 (25-26 Sep): to 203.0 mm = Phaya Thai District Office (inside the polder; 210.0 at Chatuchak, 205.5
      Wang Thonglang, 203.5 Saphan Sung nearby);
    model h 43-60 (26 Sep 07:00 to 27 Sep 00:00): to 33.5 mm = Din Daeng station, 07:00 26 -> 07:00 27 Sep (the whole
      24 h total is put in the 17 h inside the window: a small overestimate, stated);
    model h 60-72: no rain (recession).
- Pumps (case/pumps.py): the four outlet stations of prepare_bangkok_dd.py (39 m3/s, JICA Table 3.14), start 0.0 m MSL.
  Receiving levels from ThaiWater / HII gauges (inputs/bangkok/thaiwater_2026-11, api-v3.thaiwater.net waterlevel_graph,
  m MSL): S -> Khlong Saen Saep at Asok (AIT001, bank 2.39 m); E -> Khlong Lat Phrao at Wat Bang Bua (BKK021, bank 2.20 m);
  N and W (Khlong Bang Sue, Khlong Prem Prachakon, both joining the Chao Phraya) -> Chao Phraya at Samsen (RID C.12,
  bank 2.26 m). Pump curve as X-JKT / X-ROT: rated head Hr = bank - start, shut-off head 1.5 Hr.
    benign ("on"): each receiving khlong held at its level at model h 0 (canals pre-lowered by BMA before the storm);
    adverse ("out", as happened): the measured levels, and a station stops while its receiving khlong is at or above its
      critical level (maalstop; BMA: "once the water level in Saen Saep falls, we have more room to pump into it", Nation
      Thailand 29 Sep 2026; press: the major canals "remained at critical levels"). Critical level = the HII public scale's
      "high water" class, ground + 0.70 x (bank - ground) of the gauge (Asok 1.82 m, Bang Bua 1.44 m); for the Chao
      Phraya gauge (ground = river bed) the bank (2.26 m).
- Arm A (local storage, stylised): Bueng Makkasan's documented retention (350,000 m3) doubled: its bed lowered uniformly
  by 350,000 m3 / area. Local area = the pond plus a 500 m ring inside the domain (as X-JKT). static_XBKK-A.npz.
- Zones (output only, run_city --zone-lines): zone_khwaeng / zone_khet = HDX COD-AB Thailand admin 3 / 2 (v01, valid
  22 Jan 2022), centre-in-polygon; zone_grid1km; zone_armA (0 pond, 1 ring, 2 rest). Level groups: Bueng Makkasan,
  each outlet group, other water.
Writes events/ev20260924dd.json, pumps_{on,out}.npz, pumps_dd.json, static_XBKK-A.npz, arm_A_local.npy, arm_A.json,
zone_lines_xbkk.npz, zones_xbkk.json, level_groups_xbkk.npz, xbkk_event.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402

ICT = timezone(timedelta(hours=7))
T0 = datetime(2026, 9, 24, 12, 0, tzinfo=ICT)
RUN_H = 72.0
DAY_RULES = ((0.0, 19.0, None), (19.0, 43.0, 203.0), (43.0, 60.0, 33.5))
GAUGES = {"S": ("852087", 2.39, 0.50, "Khlong Saen Saep at Asok (HII AIT001)"),
          "E": ("1", 2.20, -0.33, "Khlong Lat Phrao at Wat Bang Bua (HII BKK021)"),
          "N": ("2599", 2.26, None, "Chao Phraya at Samsen (RID C.12)"),
          "W": ("2599", 2.26, None, "Chao Phraya at Samsen (RID C.12)")}
HIGH_WATER = 0.70          # HII public scale: > 70 % of bank-full depth = "high water" (nam mak), > 100 % = overflow
SHUTOFF_X = 1.5
STEP_S = 600.0
ARM_A_M3 = 350000.0
LOCAL_RING_M = 500.0


def gauge(sid):
    p = inputs(load_city("bangkok_dd"), "thaiwater_2026-11") / f"graph_{sid}.json"
    g = json.loads(p.read_text())["data"]["graph_data"]
    t = np.array([(datetime.strptime(x["datetime"], "%Y-%m-%d %H:%M").replace(tzinfo=ICT) - T0).total_seconds()
                  for x in g if x["value"] is not None])
    v = np.array([x["value"] for x in g if x["value"] is not None], float)
    return t, v


def main():
    c = load_city("bangkok_dd")
    out = derived(c)
    (out / "events").mkdir(exist_ok=True)
    st = dict(np.load(out / "static.npz"))
    g = json.loads(str(st["grid"]))
    dom = st["domain"]
    rr, cc = np.nonzero(dom)
    rep = {"rules": __doc__.split("\n\n")[1]}

    # ---- rain
    src = json.loads((Path(__file__).resolve().parents[1] / "derived/bangkok/events/ev20260925.json").read_text())
    f0 = src["scaling"]["factor"]
    raw = np.array(src["mm_h"]) / f0                                  # half-hourly mm/h, unscaled
    if len(raw) != 120 or src["window_ist"][0] != "2026-09-24T12:00:00+07:00":
        raise SystemExit("unexpected source event")
    mmh = np.zeros(int(RUN_H * 2))
    mmh[:raw.size] = raw
    days = []
    for h0, h1, target in DAY_RULES:
        s = slice(int(h0 * 2), int(h1 * 2))
        r_mm = float((mmh[s] * 0.5).sum())
        fac = 1.0 if target is None else target / r_mm
        mmh[s] *= fac
        days.append({"model_h": [h0, h1], "imerg_raw_mm": r_mm, "target_mm": target, "factor": fac})
    t_s = np.arange(mmh.size) * 1800.0
    hourly = (mmh * 0.5).reshape(-1, 2).sum(1)
    ev = {"event": "ev20260924dd", "window_ict": [T0.isoformat(), (T0 + timedelta(hours=RUN_H)).isoformat()],
          "imerg": src["imerg"] + " (unscaled, then per gauge-day factors)", "scaling": {"scaled": True, "days": days},
          "checks": [], "depth_mm": float((mmh * 0.5).sum()), "peak_mm_h": float(hourly.max()),
          "peak_hour_start_ict": (T0 + timedelta(hours=int(hourly.argmax()))).isoformat(), "run_hours": RUN_H,
          "block_start_s": t_s.tolist(), "block_end_s": (t_s + 1800.0).tolist(), "mm_h": mmh.tolist()}
    (out / "events" / "ev20260924dd.json").write_text(json.dumps(ev))
    rep["rain"] = {k: ev[k] for k in ("depth_mm", "peak_mm_h", "peak_hour_start_ict")} | {"days": days}

    # ---- pumps
    s_ = np.load(out / "stations.npz")
    start = s_["start_level_m"]
    grid_t = np.arange(-7200.0, (RUN_H + 2) * 3600.0 + 1.0, STEP_S)
    lv, bank, names, stop = [], [], [], []
    for k in "SENW":
        sid, b, gr, nm = GAUGES[k]
        stop.append(b if gr is None else gr + HIGH_WATER * (b - gr))
        tg, vg = gauge(sid)
        if tg.min() > grid_t[0] or tg.max() < grid_t[-1]:
            raise SystemExit(f"gauge {sid} does not cover the run")
        lv.append(np.interp(grid_t, tg, vg)); bank.append(b); names.append(nm)
    lv = np.array(lv).T                                                # (time, station)
    bank = np.array(bank)
    hr = bank - start
    h0 = SHUTOFF_X * hr
    base = dict(intake_cell=s_["intake_cell"], intake_station=s_["intake_station"], start_level_m=start,
                capacity_m3ps=s_["capacity_m3ps"], outlet_cell=np.full(4, -1), names=s_["names"], rated_head_m=hr, shutoff_head_m=h0)
    at0 = lv[np.argmin(np.abs(grid_t))]
    np.savez(out / "pumps_on.npz", **base, outside_t_s=np.array([grid_t[0], grid_t[-1]]), outside_m=np.vstack([at0, at0]))
    stop = np.array(stop)
    np.savez(out / "pumps_out.npz", **base, outside_t_s=grid_t, outside_m=lv, stop_level_m=stop)
    inwin = (grid_t >= 0) & (grid_t <= RUN_H * 3600)
    above = lv[inwin] >= stop
    rep["pumps"] = {"stations": [str(x) for x in s_["names"]], "capacity_m3ps": s_["capacity_m3ps"].tolist(),
                    "gauges": names, "bank_m": bank.tolist(), "rated_head_m": hr.tolist(), "shutoff_head_m": h0.tolist(),
                    "benign_level_m": at0.tolist(), "adverse_max_m": lv[inwin].max(0).tolist(),
                    "stop_level_m": stop.tolist(), "adverse_hours_stopped": (above.sum(0) * STEP_S / 3600).tolist(),
                    "adverse_capacity_hours_lost_m3": float((above * s_["capacity_m3ps"][None, :]).sum() * STEP_S),
                    "adverse_first_stop_model_h": [float(grid_t[inwin][np.argmax(above[:, i])] / 3600) if above[:, i].any() else None for i in range(4)]}
    (out / "pumps_dd.json").write_text(json.dumps(rep["pumps"], indent=1))

    # ---- arm A: Bueng Makkasan doubled
    mak = st["pond"] == 3
    dz = ARM_A_M3 / float(mak.sum() * g["cell"] ** 2)
    a = dict(st)
    a["z_bed"] = np.where(mak, st["z_bed"] - dz, st["z_bed"]).astype(np.float32)
    a["z_filled"] = np.where(mak, st["z_filled"] - dz, st["z_filled"]).astype(np.float32)
    np.savez_compressed(out / "static_XBKK-A.npz", **a)
    from scipy import ndimage
    ring = ndimage.binary_dilation(mak, iterations=int(round(LOCAL_RING_M / g["cell"]))) & dom
    np.save(out / "arm_A_local.npy", ring)
    rep["arm_A"] = {"pond_ha": float(mak.sum() * g["cell"] ** 2 / 1e4), "lowered_m": dz, "added_m3": ARM_A_M3,
                    "local_area_km2": float(ring.sum() * g["cell"] ** 2 / 1e6), "local_people": float(st["people"][ring].sum())}
    (out / "arm_A.json").write_text(json.dumps(rep["arm_A"], indent=1))

    # ---- zones and level groups (per triangle: pixel k -> 2k, 2k+1)
    import shapefile
    from pyproj import Transformer
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree
    x = g["x0"] + (cc + 0.5) * g["cell"]; y = g["y1"] - (rr + 0.5) * g["cell"]
    lon, lat = Transformer.from_crs(g["crs"], 4326, always_xy=True).transform(x, y)
    pts = [Point(a_, b_) for a_, b_ in zip(lon, lat)]
    shp = inputs(c, "admin_boundaries_2026-11") / "shp"
    zones, names_out = {}, {}
    for lvl, fn, pk, nk in (("khwaeng", "tha_admin3", "adm3_pcode", "adm3_name"), ("khet", "tha_admin2", "adm2_pcode", "adm2_name")):
        r = shapefile.Reader(str(shp / fn))
        recs = [(sr.record.as_dict(), shape(sr.shape.__geo_interface__)) for sr in r.iterShapeRecords() if sr.record["adm1_pcode"] == "TH10"]
        tree = STRtree([gm for _, gm in recs])
        idx = np.full(len(pts), -1, np.int64)
        for i, p in enumerate(pts):
            for j in tree.query(p):
                if recs[int(j)][1].contains(p):
                    idx[i] = int(j); break
        present = sorted(set(recs[j][0][pk] for j in idx[idx >= 0]))
        code = {pc: n for n, pc in enumerate(present)}
        zid = np.array([code[recs[j][0][pk]] if j >= 0 else -1 for j in idx], np.int64)
        zones[f"zone_{lvl}"] = np.repeat(zid, 2)
        names_out[lvl] = {str(code[pc]): f"{pc} {next(rc[nk] for rc, _ in recs if rc[pk] == pc)}" for pc in present}
        rep[f"zones_{lvl}"] = {"n": len(present), "unassigned_pixels": int((zid < 0).sum())}
    zones["zone_grid1km"] = np.repeat(((g["y1"] - y) // 1000).astype(np.int64) * 100 + ((x - g["x0"]) // 1000).astype(np.int64), 2)
    za = np.where(mak[rr, cc], 0, np.where(ring[rr, cc], 1, 2))
    zones["zone_armA"] = np.repeat(za.astype(np.int64), 2)
    np.savez(out / "zone_lines_xbkk.npz", **zones)
    (out / "zones_xbkk.json").write_text(json.dumps(names_out, ensure_ascii=False, indent=1))
    outlet = st["outlet"][rr, cc]
    water = st["channel"][rr, cc]
    grp = np.where(mak[rr, cc], 0, np.where(outlet > 0, outlet, np.where(water, 5, -1)))
    np.savez(out / "level_groups_xbkk.npz", group=np.repeat(grp.astype(np.int64), 2),
             names=np.array(["Bueng Makkasan", "outlets S (Saen Saep)", "outlets E (Lat Phrao)", "outlets N (Bang Sue)",
                             "outlets W (Prem Prachakon)", "other water / drains"]))
    (out / "xbkk_event.json").write_text(json.dumps(rep, indent=1, default=float, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "rules"}, indent=1, default=float, ensure_ascii=False))


if __name__ == "__main__":
    main()
