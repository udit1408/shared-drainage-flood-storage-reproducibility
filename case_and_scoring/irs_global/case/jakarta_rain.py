"""Jakarta Pluit X-JKT storm, 1 Jan 2020 (7 Nov 2026): IMERG Final half-hourly scaled to the BMKG gauges (lock A20).

    PYTHONPATH=case python case/jakarta_rain.py

Rule (lock A20): IMERG Final half-hourly (mm/h, 0.1 deg; inputs/jakarta/imerg_hh/) x 1.73, one factor for every cell
and half-hour (timing and spatial pattern kept). Areal mean over the domain: each IMERG cell weighted by the number
of domain pixels whose centres fall in it; uniform over the domain, as the other event storms (case/event_rain.py).
Window: 31 Dec 2019 00:00 UTC to 2 Jan 2020 00:00 UTC (48 h; the BMKG gauge day 31 Dec 07:00 WIB - 1 Jan 07:00 WIB
is 31 Dec 00-24 UTC). Writes derived/jakarta_pluit/events/ev20200101.json (x 1.73) and ev20200101raw.json (x 1,
the A20 sensitivity), plus the half-hourly series as CSV.
"""

import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402

FACTOR_A20 = 1.73
T0 = datetime(2019, 12, 31, 0, 0, tzinfo=timezone.utc)
T1 = datetime(2020, 1, 2, 0, 0, tzinfo=timezone.utc)
RUN_HOURS = 48.0


def main():
    from pyproj import Transformer
    c = load_city("jakarta_pluit")
    out = derived(c)
    st = np.load(out / "static.npz")
    g = json.loads(str(st["grid"]))
    rr, cc = np.nonzero(st["domain"])
    x = g["x0"] + (cc + 0.5) * g["cell"]
    y = g["y1"] - (rr + 0.5) * g["cell"]
    lon, lat = Transformer.from_crs(g["crs"], 4326, always_xy=True).transform(x, y)
    f = next(inputs(c, "imerg_hh").glob("imerg_final_hh_*.csv"))
    rows = list(csv.reader(open(f)))
    cols = rows[0][1:]
    centres = np.array([[float(v) for v in k.split("_")] for k in cols])          # (lon, lat) of 0.1 deg cells
    ci = np.argmin((lon[:, None] - centres[None, :, 0]) ** 2 + (lat[:, None] - centres[None, :, 1]) ** 2, axis=1)
    w = np.bincount(ci, minlength=len(cols)).astype(float)
    if np.any(np.abs(lon - centres[ci, 0]) > 0.0501) or np.any(np.abs(lat - centres[ci, 1]) > 0.0501):
        raise SystemExit("domain pixel outside the IMERG grid")
    w /= w.sum()
    ser = []
    for r in rows[1:]:
        start = datetime.strptime(r[0], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
        if T0 <= start < T1:
            ser.append((start, float(np.dot(w, np.array(r[1:], float)))))       # mm/h, areal mean
    ser.sort()
    t_s = np.array([(s - T0).total_seconds() for s, _ in ser])
    if t_s[0] != 0.0 or np.any(np.diff(t_s) != 1800.0) or t_s[-1] != (T1 - T0).total_seconds() - 1800.0:
        raise SystemExit("IMERG series has gaps in the window")
    mmh = np.array([v for _, v in ser])
    with open(out / "imerg_ev20200101_hh.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["start_utc", "areal_mean_mm_h_unscaled", "scaled_mm_h_x1.73"])
        for (s, v) in ser:
            wr.writerow([s.isoformat(), f"{v:.4f}", f"{v * FACTOR_A20:.4f}"])
    hourly = (mmh * 0.5).reshape(-1, 2).sum(1)
    used = {cols[k]: round(float(w[k]), 4) for k in np.flatnonzero(w)}
    (out / "events").mkdir(exist_ok=True)
    for name, fac in (("ev20200101", FACTOR_A20), ("ev20200101raw", 1.0)):
        ev = {"event": name, "window_utc": [T0.isoformat(), T1.isoformat()],
              "imerg": f"IMERG Final V07 half-hourly, areal mean of {len(used)} 0.1-deg cells weighted by domain pixels",
              "imerg_cell_weights": used,
              "scaling": {"scaled": fac != 1.0, "factor": fac,
                          "rule": "lock A20: x 1.73 = sum of 21 BMKG gauge totals / sum of IMERG at their cells "
                                  "(inputs/jakarta/gauges_2026-11/)" if fac != 1.0 else "unscaled (A20 sensitivity)"},
              "checks": [], "depth_mm": float((mmh * fac * 0.5).sum()), "peak_mm_h": float(hourly.max() * fac),
              "peak_hour_start_utc": (T0 + timedelta(hours=int(hourly.argmax()))).isoformat(),
              "run_hours": RUN_HOURS, "block_start_s": t_s.tolist(), "block_end_s": (t_s + 1800.0).tolist(),
              "mm_h": (mmh * fac).tolist()}
        (out / "events" / f"{name}.json").write_text(json.dumps(ev))
        print(name, {k: ev[k] for k in ("depth_mm", "peak_mm_h", "peak_hour_start_utc")})
    scaled = float((mmh * FACTOR_A20 * 0.5).sum())
    (out / "rain_design.json").write_text(json.dumps({
        "source": "none: X-JKT runs use the observed event ev20200101 (IMERG x 1.73, lock A20) or ev20200101raw only; "
                  "this file only satisfies case/scenarios.py",
        "design_depth_mm": round(scaled, 2), "storm_hours": 24.0,
        "hyetograph": "not used (event runs: derived/jakarta_pluit/events/)",
        "storm_sizes": {"x1.0": {"depth_mm": round(scaled, 2), "return_period_yr": None}}}, indent=1))
    print("cells used:", used)
    print("hourly mm (unscaled):", np.round(hourly, 1).tolist())


if __name__ == "__main__":
    main()
