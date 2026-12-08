"""Per-reach bank exchange: FloodAstra+ (node_exchange_m3) vs MIKE+ lateral link outflows.

    python compare_exchange.py <run_folder> <hours>

MIKE+ LeftLatLinkOutflow/RightLatLinkOutflow are integrated over [0, hours] (trapezoid on the
hourly output). FloodAstra+ volumes are signed + = channel -> floodplain.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import surat_case as sc


def main(run: str, hours: int) -> None:
    run_dir = Path(run)
    scen = run_dir.name.split("_")[0]
    net, _, hp, _, _ = sc.build_network(scen)
    ours = np.load(run_dir / "node_exchange_m3.npy")
    reach_of = {}
    for (r, _c), i in hp.items():
        reach_of.setdefault(i, r)
    o = pd.Series({r: 0.0 for r in set(reach_of.values())})
    for i, r in reach_of.items():
        o[r] += float(ours[i])
    df = pd.read_csv(sc.EXP / f"network_{scen}/results_timeseries.csv.gz", index_col=0)
    m = {}
    for c in df.columns:
        if "LatLinkOutflow" in c:
            reach = c.split(":")[1]
            v = df[c].to_numpy(float)[: hours + 1]
            m[reach] = m.get(reach, 0.0) + float(np.trapezoid(v, dx=3600.0))
    m = pd.Series(m)
    out = pd.DataFrame({"floodastra_ch_to_fp_m3": o, "mike_latlink_outflow_integral_m3": m}).fillna(0.0)
    print(out.round(0).to_string())
    print("\nIf MIKE's 'outflow' is + = river -> surface, the columns should share signs;"
          " if + = surface -> river, they should be opposite.")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
