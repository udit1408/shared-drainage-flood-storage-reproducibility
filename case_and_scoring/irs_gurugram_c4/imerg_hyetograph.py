"""Hourly hyetographs for the 2026 Gurugram storms: NASA GPM IMERG Late (V07C) half-hourly timing, Gurugram-mean,
scaled to the gauge totals in observations/storms.csv. Writes inputs/rain/hyetograph_<storm>.csv (same format as
the production hyetographs) and a JSON summary.

    python case/imerg_hyetograph.py [STORM_ID ...]      # default: all storms; the summary JSON is merged, not replaced

Unscaled storms (gauge_mm None, no citable gauge total) keep the IMERG depths (scale factor 1).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "inputs/imerg_late_hh"
BOX = (28.33, 28.56, 76.90, 77.14)          # lat_min, lat_max, lon_min, lon_max (model domain)
IST = pd.Timedelta(hours=5, minutes=30)
STORMS = {   # window (IST), scaling window (IST) and gauge total over it (mm), from observations/storms.csv
    "G2026_0707": dict(start="2026-07-07 08:00", end="2026-07-08 08:00", scale=("2026-07-07 00:00", "2026-07-08 00:00"), gauge_mm=83.0,
                       note="83 mm on 7 Jul (PTI official; Tribune max 82 mm); main burst 14:00-16:00"),
    "G2026_0824": dict(start="2026-08-24 06:00", end="2026-08-25 00:00", scale=("2026-08-24 08:00", "2026-08-24 17:00"), gauge_mm=75.0,
                       note="Gurugram tehsil 75 mm 08:00-17:00 (district administration); heavy 12:00-13:00"),
    # A7 part 2 (26 Oct 2026)
    "G2026_0728": dict(start="2026-07-28 08:00", end="2026-07-29 00:00", scale=("2026-07-28 08:00", "2026-07-29 00:00"), gauge_mm=35.0,
                       note="35 mm in ~40 min on the afternoon of 28 Jul (PTI via ThePrint, no station named); scaled over the whole "
                            "IMERG event (rain 09:00-16:00 and a trace at 19:00-20:30); reports 14:41-20:26"),
    # 6-8 Aug: two events. IMERG shows a burst on 6 Aug 02:00-07:00 with a tail to 14:00, then about 15 h with almost no
    # rain (6 Aug 15:00 to 7 Aug 05:00), then rain 7 Aug 06:00-20:00 and a second burst 8 Aug 01:00-07:00 after a gap
    # of only ~4 h. So 6 Aug is one event and 7-8 Aug another.
    "G2026_0806": dict(start="2026-08-05 08:00", end="2026-08-07 00:00", scale=("2026-08-05 08:00", "2026-08-06 08:00"), gauge_mm=97.0,
                       note="97 mm district average and Gurugram tehsil, 08:00 5 Aug to 08:00 6 Aug (DC Gurugram advisory via "
                            "India.com); main burst 02:00-07:00 6 Aug; reports 07:04-16:10 6 Aug"),
    "G2026_0807": dict(start="2026-08-07 06:00", end="2026-08-08 16:00", scale=("2026-08-07 08:00", "2026-08-07 17:00"), gauge_mm=60.0,
                       note="60 mm district, 08:00-17:00 7 Aug (DDMA / DC Gurugram advisory via NewsDrum/PTI); the same factor "
                            "is applied to the 8 Aug 01:00-07:00 burst (no gauge total found); reports 16:09 7 Aug to 12:01 8 Aug"),
}


def series() -> pd.Series:
    vals, times = [], []
    for f in sorted(glob.glob(str(SRC / "*.HDF5"))):
        with h5py.File(f) as h:
            g = h["Grid"]
            lon, lat = g["lon"][:], g["lat"][:]
            p = g["precipitation"][0]                     # (lon, lat), mm/h
            lo, la = (lon >= BOX[2]) & (lon <= BOX[3]), (lat >= BOX[0]) & (lat <= BOX[1])
            sub = p[np.ix_(lo, la)].astype(float)
            sub[sub < 0] = np.nan
            t0 = pd.Timestamp("1980-01-06") + pd.Timedelta(seconds=float(g["time"][0]))
        vals.append(np.nanmean(sub)); times.append(t0 + IST)
    return pd.Series(vals, index=pd.DatetimeIndex(times)).sort_index()   # mm/h, half-hour starts, IST


def main() -> None:
    import sys
    s = series()
    summ = ROOT / "inputs/rain/hyetographs_2026_summary.json"
    out = json.loads(summ.read_text()) if summ.exists() else {}
    for sid in (sys.argv[1:] or list(STORMS)):
        c = STORMS[sid]
        w = s[(s.index >= c["start"]) & (s.index < c["end"])]
        sc = s[(s.index >= c["scale"][0]) & (s.index < c["scale"][1])]
        imerg_mm = float((sc * 0.5).sum())
        k = 1.0 if c["gauge_mm"] is None else (c["gauge_mm"] / imerg_mm if imerg_mm > 0 else float("nan"))
        hourly = (w * 0.5).resample("1h").sum() * k                       # mm per hour, scaled
        t = np.arange(len(hourly)) * 60.0
        df = pd.DataFrame({"step": np.arange(1, len(hourly) + 1), "start_min": t, "end_min": t + 60.0, "duration_min": 60.0,
                           "intensity_mmhr": hourly.values, "depth_mm": hourly.values})
        df.to_csv(ROOT / f"inputs/rain/hyetograph_{sid}.csv", index=False)
        out[sid] = {"window_ist": [c["start"], c["end"]], "imerg_mm_in_scaling_window": round(imerg_mm, 1), "gauge_mm": c["gauge_mm"],
                    "scale_factor": round(k, 2), "event_total_mm": round(float(hourly.sum()), 1), "peak_hour_ist": str(hourly.idxmax()),
                    "peak_mm_h": round(float(hourly.max()), 1), "hours": len(hourly), "note": c["note"],
                    "source": "NASA GPM IMERG Late Run V07C half-hourly (GPM_3IMERGHHL), Gurugram box mean"}
        print(sid, json.dumps(out[sid], indent=1))
    summ.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
