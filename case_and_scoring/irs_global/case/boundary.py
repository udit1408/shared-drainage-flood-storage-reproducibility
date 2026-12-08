"""Water-level boundaries for the global tier (numpy only; used by scenarios.py).

Two generic types, chosen in the city config (`boundary.type`):
- river_stage (inland cities on rivers, e.g. Dhaka, Bangkok's Chao Phraya): constant stage per bank edge, inverse-
  distance (power 2) interpolation of gauge levels (e.g. official danger levels = monsoon high stage).
- harmonic_tide (coastal cities, e.g. Jakarta, Mumbai, the Gulf of Thailand for Bangkok): sea level
  eta(t) = z0 + sum_k A_k cos(omega_k (t - t_peak)), all constituents in phase at t_peak (spring tide with the
  diurnal constituents also at high water: an upper spring tide), t_peak aligned with the rain peak. Amplitudes from
  published harmonic constants (cited in the city config); no nodal corrections. A config with a missing amplitude
  is refused.
"""

from __future__ import annotations

import numpy as np

# constituent speeds, degrees per hour (Schureman 1958)
SPEED_DEG_H = {"M2": 28.9841042, "S2": 30.0, "N2": 28.4397295, "K2": 30.0821373, "K1": 15.0410686,
               "O1": 13.9430356, "P1": 14.9589314, "Q1": 13.3986609, "M4": 57.9682084, "MS4": 58.9841042}


def idw_stage(xy: np.ndarray, gauges_xy: np.ndarray, levels: np.ndarray, power: float = 2.0) -> np.ndarray:
    d = np.hypot(xy[:, None, 0] - gauges_xy[None, :, 0], xy[:, None, 1] - gauges_xy[None, :, 1])
    w = 1.0 / np.maximum(d, 1.0) ** power
    return (w * levels[None, :]).sum(1) / w.sum(1)


def tide_series(b: dict, t_peak_s: float, t_end_s: float, dt_s: float = 300.0):
    """(times s, levels m) of the harmonic spring tide peaking at t_peak_s."""
    cons = b["constituents"]
    missing = [k for k, a in cons.items() if a is None]
    if missing or b.get("z0_m") is None:
        raise SystemExit(f"harmonic_tide: amplitudes or z0 missing for {missing or ['z0_m']}; fill from a cited source")
    t = np.arange(-3600.0, t_end_s + 3600.0 + dt_s, dt_s)
    eta = np.full(t.shape, float(b["z0_m"]))
    for k, a in cons.items():
        w = np.radians(SPEED_DEG_H[k]) / 3600.0
        eta += float(a) * np.cos(w * (t - t_peak_s))
    return t, eta


def describe(b: dict, stage_key: str = "level_m") -> dict:
    if b["type"] == "river_stage":
        g = b["gauges"]
        return {"type": "river_stage", "rule": b.get("stage_rules", {}).get(stage_key, b.get("stage_rule")),
                "gauges_config": {k: v[stage_key] for k, v in g.items()}, "datum_note": b.get("datum_note")}
    return {"type": "harmonic_tide", "station": b.get("station"), "constituents_m": b.get("constituents"),
            "z0_m": b.get("z0_m"), "source": b.get("source"), "rule": b.get("spring_rule")}
