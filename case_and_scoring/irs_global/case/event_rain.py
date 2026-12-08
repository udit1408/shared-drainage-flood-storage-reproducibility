"""Observed event storms from IMERG Late half-hourly (V07) for spot checks against flood reports.

    ~/miniconda3/envs/hec-hydrology/bin/python case/event_rain.py ahmedabad

Rule (Ahmedabad spot check, notes/ahmedabad_validation_passrule.md; window rule fixed before any event run):
- Areal mean over the IMERG 0.1 deg cells whose centres lie inside the city window bbox_ll ("city box"), uniform
  over the domain (as the design storms), half-hour blocks.
- Window: 12:00 IST on the day before the first report date to 24:00 IST on the last report date; the run continues
  6 h after the window. The model starts dry (the river at its held level).
- Scaling: if a citable AMC/IMD *daily* (24 h) gauge total exists for a day of the event, the whole event series is
  multiplied by gauge total / IMERG total over the same 24 h; otherwise unscaled. Partial-day totals are reported as
  a check only.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))
TZ = {"ahmedabad": IST, "dubai": timezone(timedelta(hours=4)), "sharjah": timezone(timedelta(hours=4)),
      "houston": timezone(timedelta(hours=-5)), "jakarta": timezone(timedelta(hours=7)),
      "dhaka": timezone(timedelta(hours=6)), "bangkok": timezone(timedelta(hours=7))}

# Ahmedabad events (dates with >= 20 reports, from the registered rule) and the gauge totals found (26 Oct 2026).
# AMC rain-gauge network figures as reported by DeshGujarat (AMC flood control data; no AMC/IMD primary page found).
EVENTS = {
    "ahmedabad": [
        {"name": "ev20260731", "days": ["2026-07-31", "2026-08-01"],
         "gauge_daily": {"total_mm": 3.01 * 25.4, "start_ist": "2026-07-31T06:00", "end_ist": "2026-08-01T06:00",
                         "source": "AMC city-average rainfall 06:00 31 Jul - 06:00 1 Aug 2026 (3.01 in), reported in "
                                   "DeshGujarat, 'Ahmedabad City Wakes Up to 3 Inches of Rain; Here's Area-Wise "
                                   "Rainfall Data', 1 Aug 2026, deshgujarat.com/2026/08/01/..."},
         "checks": []},
        {"name": "ev20260914", "days": ["2026-09-14"], "gauge_daily": None,
         "checks": [{"total_mm": 3.38 * 25.4, "start_ist": "2026-09-14T06:00", "end_ist": "2026-09-14T18:00",
                     "source": "AMC city average 06-18 IST 14 Sep 2026 (3.38 in; 12 h, not a daily total), "
                               "DeshGujarat 14 Sep 2026 'Up to 5.63 inches of rain in Ahmedabad city in 12 hours'"}]},
        {"name": "ev20260918", "days": ["2026-09-18"], "gauge_daily": None,
         "checks": [{"total_mm": 2.77 * 25.4, "start_ist": "2026-09-18T06:00", "end_ist": "2026-09-18T10:00",
                     "source": "AMC city average 06-10 IST 18 Sep 2026 (2.77 in; 4 h), DeshGujarat 18 Sep 2026 "
                               "'Heavy rain lashes Ahmedabad amid IMD yellow alert'"},
                    {"total_mm": 2.87 * 25.4, "start_ist": "2026-09-18T06:00", "end_ist": "2026-09-18T14:00",
                     "source": "SEOC Ahmedabad city 06-14 IST 18 Sep 2026 (2.87 in; 8 h), DeshGujarat 18 Sep 2026 "
                               "'Gujarat sees widespread rain; Ahmedabad city tops the chart'"}]},
    ],
    # Dubai, 16 Apr 2024 (event case for a later check; Udit 27 Oct). IMERG Final half-hourly V07 (available for 2024).
    # Gauge: Dubai International 144 mm, 16 Apr 00-24 UTC = 04:00 16 Apr - 04:00 17 Apr GST (ECMWF Newsletter 180,
    # Magnusson, Hewson & Chevallier 2024, from the airport SYNOP; ~144 mm also in Rao et al. 2026 Sci. Rep. 16:21837).
    # A single-station total used as the city scaling target (a point, not an areal mean: stated).
    "dubai": [
        {"name": "ev20240416", "days": ["2024-04-16"],
         "gauge_daily": {"total_mm": 144.0, "start_ist": "2024-04-16T04:00", "end_ist": "2024-04-17T04:00",
                         "source": "Dubai International 144 mm 16 Apr 2024 00-24 UTC (ECMWF Newsletter 180)"},
         "checks": []},
    ],
}


# Global-tier event checks (27-28 Oct 2026; same window rule: 12:00 local the day before the first event day to 24:00 on
# the last event day, run + 6 h; dry start). No citable areal gauge totals for these, so the series are unscaled
# (stated in the result note); ("days" are local dates).
#  - houston ev20170825: Hurricane Harvey, NCEP Stage IV hourly (gauge-corrected radar; the areal mean over the city
#    box), 26-30 Aug 2017 CDT.
#  - jakarta ev20200101: 1 Jan 2020 floods, IMERG Final half-hourly V07.
#  - dhaka ev20250529: 29-30 May 2025 downpour (BMD 196 mm in 24 h to 06:00 30 May), IMERG Final half-hourly V07.
EVENTS["houston"] = [{"name": "ev20170825", "days": ["2017-08-26", "2017-08-27", "2017-08-28", "2017-08-29", "2017-08-30"],
                      "gauge_daily": None, "checks": [], "source": "stageiv"}]
EVENTS["jakarta"] = [{"name": "ev20200101", "days": ["2020-01-01"], "gauge_daily": None, "checks": []}]
EVENTS["dhaka"] = [{"name": "ev20250529", "days": ["2025-05-29", "2025-05-30"], "checks": [],
                    # BMD Dhaka station, 196 mm in the 24 h to 06:00 BST 30 May 2025 (TBS, 30 May 2025,
                    # tbsnews.net/bangladesh/dhaka-records-196mm-rainfall-24-hours-1155361): a point total used as the
                    # city scaling target (as Dubai)
                    "gauge_daily": {"total_mm": 196.0, "start_ist": "2025-05-29T06:00", "end_ist": "2025-05-30T06:00",
                                    "source": "BMD Dhaka 196 mm 24 h to 06:00 30 May 2025 (TBS news, 30 May 2025)"}}]


EVENTS["bangkok"] = [{"name": "ev20260925", "days": ["2026-09-25", "2026-09-26"], "checks": [],
                      # BMA Drainage and Sewerage Dept gauge "Thesaban Songkhro" (Chatuchak): 210.0 mm in the 24 h from 07:00
                      # 25 Sep to 07:00 26 Sep 2026 (Thai PBS, thaipbs.or.th/news/content/558661); a point gauge total used as
                      # the city scaling target (as Dubai, Dhaka). IMERG Late (Final not yet released for Sep 2026).
                      "gauge_daily": {"total_mm": 210.0, "start_ist": "2026-09-25T07:00", "end_ist": "2026-09-26T07:00",
                                      "source": "BMA DDS gauge Thesaban Songkhro 210.0 mm 07:00 25 - 07:00 26 Sep 2026 (Thai PBS)"}}]


def load_stageiv(c):
    """NCEP Stage IV hourly (1-h accumulation ending at the file time, UTC): areal mean (mm/h) over the Stage IV cells
    whose centres lie inside bbox_ll. Returns hour-start times (UTC), series, description."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import grib1
    from pyproj import Transformer
    files = sorted(inputs(c, "event_rain").glob("*/ST4.*.01h.grib"))
    lo0, la0, lo1, la1 = c["bbox_ll"]
    t, v, sel, desc = [], [], None, None
    for f in files:
        g = grib1.read(f)
        if sel is None:
            tr = Transformer.from_crs(g["proj4"], 4326, always_xy=True)
            X, Y = np.meshgrid(g["x"], g["y"])
            lo, la = tr.transform(X, Y)
            sel = (lo >= lo0) & (lo <= lo1) & (la >= la0) & (la <= la1)
            desc = f"NCEP Stage IV hourly, {int(sel.sum())} cells (4.76 km) with centres inside the city box"
        x = g["values"][sel]
        t.append(datetime.strptime(f.name.split(".")[1], "%Y%m%d%H").replace(tzinfo=timezone.utc) - timedelta(hours=1))
        v.append(float(np.nanmean(x)) if np.isfinite(x).any() else np.nan)
    load_stageiv.n_nan = int(np.isnan(v).sum())
    return np.array(t), np.array(v), desc


def load_hh(c):
    rows, head = {}, None
    files = sorted(inputs(c, "imerg_hh").glob("imerg_*_hh_*.csv"))
    load_hh.product = "Final" if all("_final_" in f.name for f in files) else "Late"
    for p in files:
        r = list(csv.reader(open(p)))
        head = r[0]
        for x in r[1:]:
            rows[x[0]] = x[1:]
    lo0, la0, lo1, la1 = c["bbox_ll"]
    cols = [k for k, h in enumerate(head[1:]) if lo0 <= float(h.split("_")[0]) <= lo1 and la0 <= float(h.split("_")[1]) <= la1]
    times = sorted(rows)
    t = np.array([datetime.strptime(s, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc) for s in times])
    v = np.array([[float(rows[s][k]) for k in cols] for s in times])
    v[v < 0] = np.nan
    return t, np.nanmean(v, axis=1), [head[1 + k] for k in cols]


def total(t, mmh, a, b):
    sel = (t >= a) & (t < b)
    return float(np.sum(mmh[sel]) * 0.5), int(sel.sum())


def main():
    c = load_city(sys.argv[1])
    tz = TZ.get(c["name"], IST)
    stage4 = any(e.get("source") == "stageiv" for e in EVENTS[c["name"]])
    if stage4:
        t, mmh, cells = load_stageiv(c)
        step = 3600.0
    else:
        t, mmh, cells = load_hh(c)
        step = 1800.0
    out = derived(c) / "events"
    out.mkdir(parents=True, exist_ok=True)
    for e in EVENTS[c["name"]]:
        d0 = datetime.fromisoformat(e["days"][0]).replace(tzinfo=tz)
        d1 = datetime.fromisoformat(e["days"][-1]).replace(tzinfo=tz) + timedelta(days=1)
        w0 = d0 - timedelta(hours=12)
        sel = (t >= w0) & (t < d1)
        n_exp = int((d1 - w0).total_seconds() / step)
        if sel.sum() != n_exp:
            raise SystemExit(f"{e['name']}: {sel.sum()} of {n_exp} blocks available")
        if np.isnan(mmh[sel]).any():
            raise SystemExit(f"{e['name']}: missing values in the window")
        series = mmh[sel]
        f, gd = 1.0, e.get("gauge_daily")
        info = {"scaled": False}
        if gd:
            a = datetime.fromisoformat(gd["start_ist"]).replace(tzinfo=tz)
            b = datetime.fromisoformat(gd["end_ist"]).replace(tzinfo=tz)
            im, n = total(t, mmh, a, b)
            f = gd["total_mm"] / im
            info = {"scaled": True, "gauge_mm": gd["total_mm"], "imerg_same_period_mm": im, "factor": f,
                    "source": gd["source"]}
        checks = []
        for ck in e.get("checks", []):
            a = datetime.fromisoformat(ck["start_ist"]).replace(tzinfo=tz)
            b = datetime.fromisoformat(ck["end_ist"]).replace(tzinfo=tz)
            im, n = total(t, mmh, a, b)
            checks.append({**ck, "imerg_same_period_mm": im, "imerg_over_gauge": im / ck["total_mm"]})
        dur = (d1 - w0).total_seconds()
        s0 = np.arange(series.size) * step
        ev = {"event": e["name"], "report_days": e["days"], "window_ist": [w0.isoformat(), d1.isoformat()],
              "imerg": (cells if stage4 else f"IMERG {load_hh.product} half-hourly V07, areal mean of cells " + ", ".join(cells)),
              "imerg_window_total_mm": float(series.sum() * step / 3600.0), "scaling": info, "checks": checks,
              "depth_mm": float(series.sum() * step / 3600.0 * f), "peak_mm_h": float(series.max() * f),
              "run_hours": dur / 3600.0 + 6.0,
              "block_start_s": s0.tolist(), "block_end_s": (s0 + step).tolist(), "mm_h": (series * f).tolist()}
        (out / f"{e['name']}.json").write_text(json.dumps(ev, indent=1))
        print(json.dumps({k: v for k, v in ev.items() if k not in ("block_start_s", "block_end_s", "mm_h")}, indent=1))


if __name__ == "__main__":
    main()
