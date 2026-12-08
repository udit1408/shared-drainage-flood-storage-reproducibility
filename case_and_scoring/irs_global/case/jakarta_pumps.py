"""Pluit pumping station for the Jakarta X-JKT mesh (7 Nov 2026): writes derived/jakarta_pluit/pumps_<arm>.npz.

    PYTHONPATH=case python case/jakarta_pumps.py

Rules (fixed before any run; source JICA 2017 ex-post evaluation, inputs/jakarta/reports_2026-11/):
- Capacity: 34 m3/s in normal time (one pump on stand-by in each of the East, Central and West stations) and 49 m3/s
  with all pumps (at >= -0.9 mPP). Modelled as two stations on Waduk Pluit: PLUIT_BASE 34 m3/s starting at the
  start-up level -1.70 mPP, and PLUIT_STANDBY 15 m3/s starting at -0.90 mPP. case/pumps.py needs disjoint intake
  sets, so the reservoir cells are split at the median x into a west (base) and an east (stand-by) half; the two
  halves are one open water body, so this changes only which cells give the water.
- Levels: mPP = m EGM2008 + 0.60 (assumed, case/prepare_jakarta.py PP_OFFSET_M).
- Outlet: Jakarta Bay, out of the domain (-1). Outside level = the measured sea level at IOC station koli (radar
  sensor "rad", 1 min, UTC), minus its 25 Dec 2019 - 10 Jan 2020 mean (= MSL = EGM2008 0, as cities/jakarta.py),
  as 10-minute medians on the model clock (t = 0 at 31 Dec 2019 00:00 UTC).
- Pump curve: the standard parabolic curve of case/pumps.py. Rated point = the station capacity at its design lift
  Hr = mean high water (mean of the daily sea-level maxima in the koli record) - start level; shut-off head
  H0 = SHUTOFF_X x Hr (generic, declared; the Pluit curves are not public). Same rule as X-ROT.
Arms: on = as above; W = both capacities x 2 (stylised); outage = both stations off (power cut, as Feb 2015 at Pluit)
over the 12 wettest hours of the A20 storm, all model hours [OUTAGE_H[0], OUTAGE_H[1]).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402
from prepare_jakarta import PLUIT_ALL_PUMPS_MPP, PLUIT_START_MPP, PP_OFFSET_M  # noqa: E402

BASE_M3PS, STANDBY_M3PS = 34.0, 15.0
SHUTOFF_X = 1.5
MIN_LIFT_M = 0.3
W_FACTOR = 2.0
T0 = datetime(2019, 12, 31, 0, 0, tzinfo=timezone.utc)
RUN_H = 48.0
STEP_S = 600.0


def koli_series(path):
    d = json.loads(Path(path).read_text())
    t = np.array([datetime.fromisoformat(x["stime"]).replace(tzinfo=timezone.utc).timestamp() for x in d if x["sensor"] == "rad"])
    v = np.array([x["slevel"] for x in d if x["sensor"] == "rad"], float)
    o = np.argsort(t)
    return t[o], v[o]


def wettest_window(ev, hours=12):
    mmh = np.array(ev["mm_h"])
    hourly = (mmh * 0.5).reshape(-1, 2).sum(1)
    s = np.convolve(hourly, np.ones(hours), "valid")
    k = int(np.argmax(s))
    return float(k), float(k + hours), float(s[k])


def main():
    c = load_city("jakarta_pluit")
    out = derived(c)
    st = np.load(out / "static.npz")
    g = json.loads(str(st["grid"]))
    dom, pond = st["domain"], st["pond"]
    rr, cc = np.nonzero(dom)                      # case/mesh.py order: pixel k -> triangles 2k, 2k+1
    k_res = np.flatnonzero(pond[rr, cc] == 1)
    x = g["x0"] + (cc[k_res] + 0.5) * g["cell"]
    west = x <= np.median(x)
    tri = lambda k: np.concatenate([2 * k, 2 * k + 1])          # noqa: E731
    cells = [tri(k_res[west]), tri(k_res[~west])]
    intake_cell = np.concatenate(cells)
    intake_station = np.concatenate([np.zeros(cells[0].size, np.int64), np.ones(cells[1].size, np.int64)])
    start = np.array([PLUIT_START_MPP, PLUIT_ALL_PUMPS_MPP]) - PP_OFFSET_M
    cap = np.array([BASE_M3PS, STANDBY_M3PS])

    t_k, v_k = koli_series(next(inputs(c, "sealevel_2026-11").glob("koli_*.json")))
    msl = float(v_k.mean())
    anom = v_k - msl
    days = np.floor((t_k - t_k[0]) / 86400.0)
    full = [dd for dd in np.unique(days) if (days == dd).sum() > 1000]           # days with most of their record
    mhw = float(np.mean([anom[days == dd].max() for dd in full]))
    t_model = t_k - T0.timestamp()
    grid_t = np.arange(-3600.0, RUN_H * 3600.0 + 3601.0, STEP_S)
    lvl = np.array([np.median(anom[(t_model >= a - STEP_S / 2) & (t_model < a + STEP_S / 2)])
                    if ((t_model >= a - STEP_S / 2) & (t_model < a + STEP_S / 2)).any() else np.nan for a in grid_t])
    ok = np.isfinite(lvl)
    lvl = np.interp(grid_t, grid_t[ok], lvl[ok])
    hr = np.maximum(mhw - start, MIN_LIFT_M)
    h0 = SHUTOFF_X * hr

    ev = json.loads((out / "events" / "ev20200101.json").read_text())
    o0, o1, o_mm = wettest_window(ev)
    base = dict(intake_cell=intake_cell, intake_station=intake_station, start_level_m=start, outlet_cell=np.array([-1, -1]),
                names=np.array(["Pluit base (34 m3/s, start -1.70 mPP)", "Pluit stand-by (15 m3/s, start -0.90 mPP)"]),
                rated_head_m=hr, shutoff_head_m=h0, outside_t_s=grid_t, outside_m=np.repeat(lvl[:, None], 2, 1))
    sched = dict(factor_t_s=np.array([o0 * 3600.0, o1 * 3600.0]), factor_m=np.array([[0.0, 0.0], [1.0, 1.0]]))
    arms = {"on": dict(capacity_m3ps=cap), "W_on": dict(capacity_m3ps=cap * W_FACTOR),
            "outage": dict(capacity_m3ps=cap, **sched), "W_outage": dict(capacity_m3ps=cap * W_FACTOR, **sched)}
    for name, extra in arms.items():
        np.savez(out / f"pumps_{name}.npz", **base, **extra)
    # lock A26 (7 Nov 2026): longer outages for the critical-duration test; the files above are unchanged.
    w0, w1, w_mm = wettest_window(ev, 24)
    sched24 = dict(factor_t_s=np.array([w0 * 3600.0, w1 * 3600.0]), factor_m=np.array([[0.0, 0.0], [1.0, 1.0]]))
    sched_all = dict(factor_t_s=np.array([-7200.0]), factor_m=np.array([[0.0, 0.0]]))
    for name, extra in {"outage24": dict(capacity_m3ps=cap, **sched24), "W_outage24": dict(capacity_m3ps=cap * W_FACTOR, **sched24),
                        "outageall": dict(capacity_m3ps=cap, **sched_all), "W_outageall": dict(capacity_m3ps=cap * W_FACTOR, **sched_all)}.items():
        np.savez(out / f"pumps_{name}.npz", **base, **extra)
    info = {"stations": base["names"].tolist(), "capacity_m3ps": cap.tolist(), "W_factor": W_FACTOR,
            "start_level_m_egm2008": start.tolist(), "start_level_mpp": [PLUIT_START_MPP, PLUIT_ALL_PUMPS_MPP],
            "pp_offset_m": PP_OFFSET_M, "intake_triangles": [int(cells[0].size), int(cells[1].size)],
            "reservoir_ha": float(k_res.size * g["cell"] ** 2 / 1e4),
            "koli": {"sensor": "rad", "record_mean_sensor_m": msl, "mhw_anomaly_m": mhw,
                     "window_anomaly_min_max_m": [float(lvl[(grid_t >= 0) & (grid_t <= RUN_H * 3600)].min()),
                                                  float(lvl[(grid_t >= 0) & (grid_t <= RUN_H * 3600)].max())]},
            "rated_head_m": hr.tolist(), "shutoff_head_m": h0.tolist(),
            "outage_model_h": [o0, o1], "outage_utc": [str(T0.timestamp() + o0 * 3600), str(T0.timestamp() + o1 * 3600)],
            "outage_storm_mm_in_window": o_mm, "outage24_model_h": [w0, w1], "outage24_storm_mm": w_mm,
            "outageall": "both stations off for the whole run (no receiver; W_outageall is identical in effect)", "rules": __doc__.split("\n\n")[2]}
    info["outage_utc"] = [datetime.fromtimestamp(T0.timestamp() + h * 3600, timezone.utc).isoformat() for h in (o0, o1)]
    (out / "pumps.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main()
