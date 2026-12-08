"""Hour-by-hour 1D comparison with MIKE+: creek level bias/MAE and cumulative bank exchange per reach.

    python compare_hourly.py <run_folder> [<run_folder> ...]

Needs net_level_hourly.npz and node_exchange_hourly_cum_m3.npz (run_case.py). MIKE+ levels are the
hourly h-point results; MIKE+ lateral-link outflows are instantaneous hourly values (reported as
the mean of the two ends of each hour, m3/s), so only the levels are directly comparable per hour.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import surat_case as sc


def main(runs: list[str]) -> None:
    for run in runs:
        run_dir = Path(run)
        scen = run_dir.name.split("_")[0]
        net, _, hp, _, _ = sc.build_network(scen)
        lv = np.load(run_dir / "net_level_hourly.npz")
        ex = np.load(run_dir / "node_exchange_hourly_cum_m3.npz")
        df = pd.read_csv(sc.EXP / f"network_{scen}/results_timeseries.csv.gz", index_col=0)
        print(f"\n=== {run_dir.name}")
        rows = []
        for key in sorted(lv.files):
            hr = int(key[1:])
            ours = lv[key]
            cum = ex[key]
            by = {}
            for (reach, ch), i in hp.items():
                col = f"WaterLevel:{reach}:{ch:g}"
                if col not in df.columns:
                    col = next((c for c in df.columns if c.startswith(f"WaterLevel:{reach}:") and
                                abs(float(c.split(":")[2]) - ch) < 1e-3), None)
                if col is None:
                    continue
                d = by.setdefault(reach, {"diff": [], "ex": 0.0, "seen": set()})
                d["diff"].append(float(ours[i]) - float(df[col].iloc[hr]))
                if i not in d["seen"]:
                    d["seen"].add(i)
                    d["ex"] += float(cum[i])
            for reach, d in sorted(by.items()):
                dd = np.array(d["diff"])
                rows.append(dict(hour=hr, reach=reach, level_bias_m=dd.mean(), level_mae_m=np.abs(dd).mean(),
                                 cum_exchange_Mm3=d["ex"] / 1e6))
        out = pd.DataFrame(rows)
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
