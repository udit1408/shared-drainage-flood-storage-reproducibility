"""Lateral inflow to the Tapi from its local catchment (Ukai to the 2D domain) for an observed event.

    python tapi_runoff.py jun2025 [--cn 85]

Rain: the event gauge series (derived/events/<event>/rain.csv), applied uniformly over the local catchment
(no gridded rain resolves these storms: ERA5 gives 55-130 mm against 414 mm observed, 22-25 Jun 2025).
Runoff: SCS curve number (Ia = 0.2 S), CN for monsoon cropland on clayey (group D) soils.
Routing: SCS triangular unit hydrograph per segment; Tc from Kirpich with flow length 1.5 sqrt(A) and slope 0.003.
Writes derived/events/<event>/tapi_lateral.csv: seconds_from_run_start, then one column per chainage (m3/s).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import surat_case as sc

EVENTS = sc.LAB / "irs_surat/derived/events"


def scs_excess_mm(rain_mm: np.ndarray, cn: float) -> np.ndarray:
    s = 25400.0 / cn - 254.0
    p = np.cumsum(rain_mm)
    q = np.where(p > 0.2 * s, (p - 0.2 * s) ** 2 / (p + 0.8 * s), 0.0)
    return np.diff(q, prepend=0.0)


def unit_hydrograph(area_km2: float, tc_h: float, dt_h: float = 1.0) -> np.ndarray:
    """m3/s per mm of excess, SCS triangle (tp = dt/2 + 0.6 Tc, base 2.67 tp)."""
    tp = dt_h / 2.0 + 0.6 * tc_h
    tb = 2.67 * tp
    qp = 0.208 * area_km2 / tp
    t = np.arange(0.0, tb + dt_h, dt_h) + dt_h
    return np.interp(t, [0.0, tp, tb], [0.0, qp, 0.0])


def kirpich_tc_h(area_km2: float, slope: float = 0.003) -> float:
    length_m = 1.5 * np.sqrt(area_km2) * 1000.0
    return max(0.0195 * length_m ** 0.77 * slope ** -0.385 / 60.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("event")
    ap.add_argument("--cn", type=float, default=85.0)
    ap.add_argument("--catchment-mm", type=float, default=None,
                    help="event catchment rain total (e.g. IMERG); the gauge series is rescaled to it (gauge timing kept)")
    ap.add_argument("--out", default="tapi_lateral.csv")
    a = ap.parse_args()
    rain = pd.read_csv(EVENTS / a.event / "rain.csv").dropna()
    if rain.empty or rain.value.sum() == 0:
        raise SystemExit(f"{a.event}: no gauge rain; lateral inflow not generated")
    t = rain.seconds_from_run_start.to_numpy(float)
    r = rain.value.to_numpy(float)
    if a.catchment_mm is not None:
        r = r * a.catchment_mm / r.sum()
    excess = scs_excess_mm(r, a.cn)
    seg = pd.read_csv(EVENTS / "tapi_lateral_areas.csv")
    seg = seg[seg.lateral_area_km2 > 0]
    out = {"seconds_from_run_start": t}
    for g in seg.itertuples():
        uh = unit_hydrograph(g.lateral_area_km2, kirpich_tc_h(g.lateral_area_km2))
        out[f"{g.chainage_m:.1f}"] = np.convolve(excess, uh)[: len(t)]
    df = pd.DataFrame(out)
    df.to_csv(EVENTS / a.event / a.out, index=False)
    total = df.drop(columns="seconds_from_run_start").sum(axis=1)
    print(f"{a.event}: rain {r.sum():.0f} mm, excess {excess.sum():.0f} mm (CN {a.cn:g}); "
          f"lateral peak {total.max():.0f} m3/s at t = {t[int(total.argmax())] / 3600:.0f} h; "
          f"volume {total.sum() * 3600 / 1e6:.0f} M m3 within the run")


if __name__ == "__main__":
    main()
