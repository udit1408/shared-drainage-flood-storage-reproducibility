"""Mac (Metal) vs DGX (CUDA) parity for one scenario run pair (ADR-0006 tolerances).

    python parity.py <mac_run_folder> <dgx_run_folder>
"""

import json
import sys
from pathlib import Path

import numpy as np

a, b = Path(sys.argv[1]), Path(sys.argv[2])
da = np.load(a / "max_depth.npz")["max_depth"].astype(np.float64)
db = np.load(b / "max_depth.npz")["max_depth"].astype(np.float64)
d = da - db
wa, wb = da >= 0.05, db >= 0.05
csi = (wa & wb).sum() / max((wa | wb).sum(), 1)
sa, sb = json.loads((a / "summary.json").read_text()), json.loads((b / "summary.json").read_text())
vol = lambda s: s["ledger_m3"]["surface_boundary_net_m3"]  # noqa: E731
res = {"max_abs_diff_m": float(np.abs(d).max()), "rmse_m": float(np.sqrt(np.mean(d * d))),
       "p999_abs_diff_m": float(np.percentile(np.abs(d), 99.9)), "wet_csi_5cm": float(csi),
       "sea_net_rel_diff": float(abs(vol(sa) - vol(sb)) / abs(vol(sa))),
       "engine": [sa.get("engine"), sb.get("engine")], "steps": [sa["steps"], sb["steps"]]}
tol = {"max_abs_diff_m": 0.01, "rmse_m": 0.002, "wet_csi_5cm": 0.99, "sea_net_rel_diff": 0.001}
res["pass"] = {k: (res[k] <= v if k != "wet_csi_5cm" else res[k] >= v) for k, v in tol.items()}
print(json.dumps(res, indent=1))
