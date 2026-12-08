"""Score a FloodAstra+ observed-event run against the khadi sensors and the Singanpur gauge.

    python validate_sensors.py <run_folder> --start "2025-09-03 00:00" [--skip-hours 24]

Sensors (MIKE+ m_Station): Mithi Creek2 9000, Bhatena Creek1 17000, Kankara Creek11 1000,
Bhedwad Creek4 5000, Singanpur causeway Tapi 98000. Kankara and Bhedwad read a fixed floor
(5.0, 5.5 m) at low water, so 'above-floor' metrics use only hours when the sensor is above it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import surat_case as sc

SENSORS = {"Mithi": ("Creek2", 9000.0, None), "Bhatena": ("Creek1", 17000.0, None),
           "Kankara": ("Creek11", 1000.0, 5.0), "Bhedwad": ("Creek4", 5000.0, 5.5),
           "Singanpur_level": ("Tapi", 98000.0, None)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--start", default="2025-09-03 00:00")
    ap.add_argument("--skip-hours", type=int, default=24)
    a = ap.parse_args()
    run = Path(a.run)
    scen = json.loads((run / "summary.json").read_text())["scenario"]
    net, _, hp, _, _ = sc.build_network(scen)
    lv = np.load(run / "net_level_hourly.npz")
    t0 = pd.Timestamp(a.start)
    hours = sorted(int(k[1:]) for k in lv.files)
    obs = pd.read_csv(sc.LAB / "irs_surat/derived/observations/sensors_hourly.csv", index_col=0, parse_dates=True)
    rows, series = [], {}
    for name, (reach, ch, floor) in SENSORS.items():
        cand = [(abs(c - ch), i) for (r, c), i in hp.items() if r == reach]
        node = min(cand)[1]
        model = pd.Series([float(lv[f"h{h:02d}"][node]) if f"h{h:02d}" in lv.files else float(lv[f"h{h:03d}"][node])
                           for h in hours], index=[t0 + pd.Timedelta(hours=h) for h in hours])
        o = obs[name].reindex(model.index)
        keep = (model.index >= t0 + pd.Timedelta(hours=a.skip_hours)) & o.notna().to_numpy()
        if not keep.any():
            continue
        m, ob = model[keep], o[keep]
        d = m - ob
        above = ob > (floor + 0.05) if floor is not None else ob == ob
        da = d[above]
        rows.append(dict(sensor=name, node_chainage=float(min(cand)[0]), n=int(keep.sum()),
                         bias_m=round(float(d.mean()), 3), rmse_m=round(float(np.sqrt((d ** 2).mean())), 3),
                         rmse_above_floor_m=round(float(np.sqrt((da ** 2).mean())), 3) if len(da) else None,
                         obs_peak=round(float(ob.max()), 2), model_peak=round(float(m.max()), 2),
                         peak_time_obs=str(ob.idxmax()), peak_time_model=str(m.idxmax()),
                         obs_rise=round(float(ob.max() - ob.min()), 2), model_rise=round(float(m.max() - m.min()), 2)))
        series[name] = pd.DataFrame({"obs": o, "model": model})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(run / "sensor_validation.csv", index=False)
    pd.concat(series, axis=1).to_csv(run / "sensor_series.csv")


if __name__ == "__main__":
    main()
