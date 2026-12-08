"""X-ROT / X-JKT 300-step gate (locks A21, A22). Reads the test300 summary.json and the case static file.

    python -I gate_x.py <test300 run dir> <expected pumps file> <static file used>

Pass when: 300 steps; every ledger value finite; |mass residual| < 1e-6 of (inputs + initial volume) (lock A23); the pumps file recorded is the one
asked for; population in the static file > 0. Prints a JSON record; exit 0 = pass, 1 = fail.
"""
import json, math, sys
from pathlib import Path
import numpy as np
run, pumps, static = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
s = json.loads((run / "summary.json").read_text())
led = s["ledger_m3"]
people = float(np.load(static)["people"][np.load(static)["domain"]].sum())
checks = {
    "steps_300": s["steps"] == 300,
    "ledger_finite": all(math.isfinite(float(v)) for v in led.values()),
    "mass_residual_lt_1e-6": abs(led["mass_residual_m3"]) < 1e-6 * (abs(led["rain_m3"]) + abs(led["inflow_m3"])
                                                                   + abs(led["initial_volume_m3"])),
    "pumps_file": (s.get("pumps") or {}).get("file") == pumps,
    "people_gt_0": people > 0,
}
print(json.dumps({"run": str(run), "checks": checks, "people": people, "residual_m3": led["mass_residual_m3"], "initial_volume_m3": led["initial_volume_m3"],
                  "pass": all(checks.values())}, indent=1))
sys.exit(0 if all(checks.values()) else 1)
