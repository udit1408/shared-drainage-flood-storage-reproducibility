"""Rotterdam X-ROT storm from KNMI gauge-adjusted radar (RAD_NL25_RAC_MFBS_EM_5min v2.0), 6 Nov 2026.

    <python with h5py + pyproj> -I case/radar_rain_rotterdam.py

Rule: areal mean of the 5-min accumulations over the radar pixels (1 km, polar stereographic) whose centres lie inside
the X-ROT domain (derived/rotterdam/static.npz), uniform over the domain, as the other event storms
(case/event_rain.py). Missing pixels (65535) are left out of the mean of that interval. Window: 13 Jul 2011 12:00 UTC
to 15 Jul 2011 00:00 UTC (36 h, the radar files on disk cover 13-15 Jul); the run continues to run_hours.
Writes derived/rotterdam/events/ev20110714.json and the 5-min series as CSV.
"""

import csv
import glob
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pyproj

REPO = Path(__file__).resolve().parents[1]
RADAR = REPO / "inputs" / "rotterdam" / "knmi_radar_2026-11" / "storm_20110713_15"
OUT = REPO / "derived" / "rotterdam"
T0 = datetime(2011, 7, 13, 12, 0, tzinfo=timezone.utc)
T1 = datetime(2011, 7, 15, 0, 0, tzinfo=timezone.utc)
RUN_HOURS = 48.0


def main():
    st = np.load(OUT / "static.npz")
    g = json.loads(str(st["grid"]))
    dom = st["domain"]
    rr, cc = np.nonzero(dom)
    x = g["x0"] + (cc + 0.5) * g["cell"]
    y = g["y1"] - (rr + 0.5) * g["cell"]
    lon, lat = pyproj.Transformer.from_crs(28992, 4326, always_xy=True).transform(x, y)
    stere = pyproj.Proj("+proj=stere +lat_0=90 +lon_0=0.0 +lat_ts=60.0 +a=6378.137 +b=6356.752 +x_0=0 +y_0=0")
    sx, sy = stere(lon, lat)
    prow, pcol = (-np.asarray(sy) - 3650.0).astype(int), np.asarray(sx).astype(int)
    pix = np.unique(np.stack([prow, pcol], 1), axis=0)
    rows = []
    for f in sorted(glob.glob(str(RADAR / "*.h5"))):
        end = datetime.strptime(Path(f).stem.split("_")[-2], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        start = end - timedelta(minutes=5)
        if start < T0 or end > T1:
            continue
        a = h5py.File(f, "r")["image1/image_data"][:][pix[:, 0], pix[:, 1]].astype(float)
        ok = a != 65535
        rows.append((start, end, float((a[ok] * 0.01).mean()) if ok.any() else 0.0, int((~ok).sum())))
    rows.sort()
    t_s = np.array([(r[0] - T0).total_seconds() for r in rows])
    if rows[0][0] != T0 or np.any(np.diff(t_s) != 300.0):
        raise SystemExit("radar series has gaps in the window")
    mm = np.array([r[2] for r in rows])
    with open(OUT / "radar_ev20110714_5min.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start_utc", "end_utc", "domain_mean_mm", "missing_pixels"])
        for r in rows:
            w.writerow([r[0].isoformat(), r[1].isoformat(), f"{r[2]:.4f}", r[3]])
    hourly = mm.reshape(-1, 12).sum(1)
    ev = {"event": "ev20110714", "window_utc": [T0.isoformat(), T1.isoformat()],
          "imerg": f"KNMI RAD_NL25_RAC_MFBS_EM_5min v2.0 (gauge-adjusted radar, 1 km, 5 min), areal mean of {len(pix)} "
                   f"radar pixels with centres inside the X-ROT domain",
          "radar_pixels": int(len(pix)), "missing_pixel_intervals": int(sum(1 for r in rows if r[3])),
          "scaling": {"scaled": False, "check": "station 344 pixel 67.8 mm vs gauge 75.3 mm on 14 Jul 2011 00-24 UTC"},
          "checks": [], "depth_mm": float(mm.sum()), "peak_mm_h": float(hourly.max()),
          "peak_hour_start_utc": (T0 + timedelta(hours=int(hourly.argmax()))).isoformat(),
          "run_hours": RUN_HOURS,
          "block_start_s": t_s.tolist(), "block_end_s": (t_s + 300.0).tolist(), "mm_h": (mm * 12.0).tolist()}
    (OUT / "events").mkdir(exist_ok=True)
    (OUT / "events" / "ev20110714.json").write_text(json.dumps(ev))
    print({k: ev[k] for k in ("radar_pixels", "depth_mm", "peak_mm_h", "peak_hour_start_utc", "missing_pixel_intervals")})
    print("hourly mm:", np.round(hourly, 1).tolist())


if __name__ == "__main__":
    main()
