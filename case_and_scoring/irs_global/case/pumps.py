"""Pumping stations: polder (2D land cells) -> receiving water (a 2D cell or out of the domain).

The station law is the engine's PUMP kind (floodastra.physics.structures): a fixed capacity while the upstream level
exceeds the start level. It is applied case-side after each surface step (operator split, as the flap gates), with
the intake spread over the station's polder: each intake cell offers the water standing above the start level
(never more than its depth), and the station takes min(capacity x factor x dt, offered), drawn from its cells in
proportion to what each offers. The volume goes to the outlet cell, or leaves the domain when outlet = -1 (counted
in the ledger as pumped_out_m3). Intake sets are disjoint (one polder per cell), so mass is conserved exactly; the
momentum of a drawn-down cell is scaled with its depth. factor = 1 (pumps on), 0.5 (partial), 0 (pumps off).

Optional pump curve (per station; NaN or absent = fixed rate): the parabolic head curve H = H0 - (H0 - Hr) (Q/Qr)^2
through the rated point (Qr = capacity, Hr = rated_head_m) and the shut-off head H0 = shutoff_head_m, i.e.
Q = Qr sqrt((H0 - H) / (H0 - Hr)), capped at 1.2 Qr at low head and zero at H >= H0. The static head H is the receiving
water level minus the start level: the outlet cell's water level, or for outlet = -1 the outside level (constant
outside_level_m, or a schedule outside_t_s / outside_m interpolated in time with set_time).

Optional outage schedule (per station; absent = constant factor, bit-identical to the code without it):
factor_t_s (times, s) and factor_m (time, station) give a piecewise-constant multiplier on the station rate. The value
from the last time <= t holds (before the first time: 1), e.g. a power cut from hour 6 to 12 is
factor_t_s = [21600, 43200], factor_m = [[0], [1]]. It multiplies capacity x factor, so factor and outage combine.

Optional stop level (maalstop; per station, NaN or absent = never stops, bit-identical to the code without it):
stop_level_m is an absolute level of the receiving water. While the receiving level (outlet cell water level, or the
outside level for outlet = -1) is above it, the station does not pump; it resumes as soon as the level is at or below
it (no hysteresis).
"""

from __future__ import annotations

import numpy as np

from floodastra.core.network_kernels import scatter_add_1d
from floodastra.physics import structures as st


class Pumps:
    def __init__(self, xp, bed, area, intake_cell, intake_station, start_level_m, capacity_m3ps, outlet_cell,
                 factor: float = 1.0, names=None, rated_head_m=None, shutoff_head_m=None, outside_level_m=None,
                 outside_t_s=None, outside_m=None, factor_t_s=None, factor_m=None, stop_level_m=None):
        intake_cell = np.asarray(intake_cell, np.int64)
        intake_station = np.asarray(intake_station, np.int64)
        start = np.asarray(start_level_m, np.float64)
        cap = np.asarray(capacity_m3ps, np.float64)
        out = np.asarray(outlet_cell, np.int64)
        ns, n = start.size, np.asarray(area).size
        if not (cap.size == out.size == ns) or intake_cell.size != intake_station.size:
            raise ValueError("station arrays must have one entry per station; intake arrays one per (cell, station)")
        if np.unique(intake_cell).size != intake_cell.size:
            raise ValueError("intake sets must be disjoint: a cell may feed only one station")
        if intake_station.min(initial=0) < 0 or intake_station.max(initial=-1) >= ns:
            raise ValueError("intake_station out of range")
        if np.any(cap < 0) or not 0.0 <= factor <= 1.0:
            raise ValueError("capacity must be >= 0 and factor in [0, 1]")
        for s in range(ns):                         # a station may not pump back into its own polder
            if out[s] >= 0 and out[s] in set(intake_cell[intake_station == s].tolist()):
                raise ValueError(f"station {s} outlet lies inside its own intake set")
        # The engine law decides on/off and the rate: up level = start + offered depth signal (on when anything
        # stands above the start level).
        s = st.Structures(np.arange(ns), np.full(ns, st.PUMP), start, np.zeros(ns), np.zeros(ns), np.zeros(ns),
                          cap * factor)
        f = lambda a: xp.array(np.asarray(a, np.float32))   # noqa: E731
        hr = np.full(ns, np.nan) if rated_head_m is None else np.asarray(rated_head_m, np.float64)
        h0 = np.full(ns, np.nan) if shutoff_head_m is None else np.asarray(shutoff_head_m, np.float64)
        curve = np.isfinite(hr) & np.isfinite(h0)
        if hr.size != ns or h0.size != ns or np.any(h0[curve] <= hr[curve]):
            raise ValueError("pump curve needs one rated and shut-off head per station, shut-off above rated")
        self.curve = bool(curve.any())
        stop = np.full(ns, np.nan) if stop_level_m is None else np.asarray(stop_level_m, np.float64)
        if stop.size != ns:
            raise ValueError("stop_level_m needs one value per station (NaN = none)")
        has_stop = np.isfinite(stop)
        self.stop_on = bool(has_stop.any())
        self.out_t, self.out_m = None, None
        if self.stop_on:
            self.has_stop, self.stop = f(has_stop.astype(np.float64)), f(np.nan_to_num(stop))
            if np.any(has_stop & (out < 0)) and outside_t_s is None and (outside_level_m is None or not np.all(
                    np.isfinite(np.asarray(outside_level_m, np.float64)[has_stop & (out < 0)]))):
                raise ValueError("stations with a stop level and outlet -1 need outside_level_m or a schedule")
        if self.curve:
            self.has_curve = f(curve.astype(np.float64))
            self.hr, self.span = f(np.where(curve, hr, 0.0)), f(np.where(curve, h0 - hr, 1.0))
            sink_curve = curve & (out < 0)
            if outside_t_s is not None:
                self.out_t, self.out_m = np.asarray(outside_t_s, np.float64), np.asarray(outside_m, np.float64).reshape(-1, ns)
                if self.out_m.shape[0] != self.out_t.size:
                    raise ValueError("outside_m must be (time, station)")
            elif sink_curve.any():
                if outside_level_m is None or not np.all(np.isfinite(np.asarray(outside_level_m, np.float64)[sink_curve])):
                    raise ValueError("stations with a curve and outlet -1 need outside_level_m or a schedule")
                self.out_t, self.out_m = None, None
            else:
                self.out_t, self.out_m = None, None
        elif self.stop_on and outside_t_s is not None:
            self.out_t, self.out_m = np.asarray(outside_t_s, np.float64), np.asarray(outside_m, np.float64).reshape(-1, ns)
            if self.out_m.shape[0] != self.out_t.size:
                raise ValueError("outside_m must be (time, station)")
        if self.curve or self.stop_on:
            lvl = np.zeros(ns) if outside_level_m is None else np.nan_to_num(np.asarray(outside_level_m, np.float64))
            self.outside = f(lvl)
            o = np.where(out >= 0, out, 0)
            self.out_cell, self.is_cell = xp.array(o.astype(np.int32)), f((out >= 0).astype(np.float64))
            self.bed_out = f(np.asarray(bed, np.float64)[o])
        self.xp, self.n, self.ns = xp, n, ns
        self.mult, self.fac_t, self.fac_m = None, None, None
        if factor_t_s is not None:
            self.fac_t = np.asarray(factor_t_s, np.float64)
            self.fac_m = np.asarray(factor_m, np.float64).reshape(-1, ns)
            if self.fac_m.shape[0] != self.fac_t.size or np.any(np.diff(self.fac_t) < 0):
                raise ValueError("factor_m must be (time, station) with factor_t_s ascending")
            if np.any(self.fac_m < 0) or np.any(self.fac_m > 1):
                raise ValueError("outage multipliers must be in [0, 1]")
            self.mult = f(np.ones(ns))
        self.sa = st.to_arrays(s, xp)
        self.ic, self.isn = xp.array(intake_cell.astype(np.int32)), xp.array(intake_station.astype(np.int32))
        self.start_c = f(start[intake_station])
        self.start = f(start)
        self.bed_c, self.area_c = f(np.asarray(bed, np.float64)[intake_cell]), f(np.asarray(area, np.float64)[intake_cell])
        self.inv_area = f(1.0 / np.asarray(area, np.float64))
        to = out >= 0
        self.to_cell, self.to_idx = bool(to.any()), xp.array(np.flatnonzero(to).astype(np.int32))
        self.to_dst = xp.array(out[to].astype(np.int32))
        self.sink = f((~to).astype(np.float64))
        self.volume_m3 = 0.0             # total pumped
        self.station_m3 = xp.zeros((ns,), dtype=xp.float64)   # per station, cumulative (output only)
        self.out_m3 = 0.0                # of which left the domain (ledger term)
        self.info = {"stations": int(ns), "curve_stations": int(curve.sum()), "intake_cells": int(intake_cell.size), "factor": float(factor), "outage_schedule": factor_t_s is not None, "stop_stations": int(has_stop.sum()),
                     "capacity_m3ps": float(cap.sum()), "capacity_on_m3ps": float(cap.sum() * factor),
                     "to_domain_cells": int(to.sum()), "names": None if names is None else list(names)[:ns],
                     "rule": __doc__.split("\n\n")[1].replace("\n", " ")}

    def set_time(self, t_s):
        """Update the outside level and the outage multiplier from their schedules (no-op without them)."""
        if self.fac_t is not None:
            k = int(np.searchsorted(self.fac_t, t_s, side="right")) - 1
            self.mult = self.xp.array((self.fac_m[k] if k >= 0 else np.ones(self.ns)).astype(np.float32))
        if self.out_t is not None:
            lvl = np.array([np.interp(t_s, self.out_t, self.out_m[:, s]) for s in range(self.ns)])
            self.outside = self.xp.array(lvl.astype(np.float32))

    def head_m(self, h):
        """Static head per station (receiving level minus start level), >= 0."""
        xp = self.xp
        recv = xp.where(self.is_cell > 0, self.bed_out + h[self.out_cell], self.outside)
        return xp.maximum(recv - self.start, 0.0)

    def apply(self, h, hu, hv, dt):
        xp = self.xp
        hc = h[self.ic]
        offer = self.area_c * xp.minimum(hc, xp.maximum(self.bed_c + hc - self.start_c, 0.0))   # m3 above start
        offered = scatter_add_1d(self.isn, offer, self.ns)
        level = self.start + xp.where(offered > 0.0, 1.0, -1.0)          # above / below the start level
        q = st.structure_discharge(xp, self.sa, level, level)            # PUMP: capacity x factor when on
        if self.curve:
            rel = xp.minimum(xp.sqrt(xp.maximum((self.span + self.hr - self.head_m(h)) / self.span, 0.0)), 1.2)
            q = q * xp.where(self.has_curve > 0, rel, 1.0)
        if self.stop_on:
            recv = xp.where(self.is_cell > 0, self.bed_out + h[self.out_cell], self.outside)
            q = q * xp.where((self.has_stop > 0) & (recv > self.stop), 0.0, 1.0)
        if self.mult is not None:
            q = q * self.mult
        v = xp.minimum(q * dt, offered)                                   # per station, m3
        frac = xp.where(offered > 0.0, v / xp.maximum(offered, 1e-30), 0.0)
        take = offer * frac[self.isn]
        dh = -scatter_add_1d(self.ic, take, self.n)
        if self.to_cell:
            dh = dh + scatter_add_1d(self.to_dst, v[self.to_idx], self.n)
        h_new = xp.maximum(h + dh * self.inv_area, 0.0)
        ratio = xp.minimum(xp.where(h > 1e-6, h_new / xp.maximum(h, 1e-6), 0.0), 1.0)
        self.volume_m3 = self.volume_m3 + xp.sum(v)
        self.station_m3 = self.station_m3 + v.astype(xp.float64)
        self.out_m3 = self.out_m3 + xp.sum(v * self.sink)
        return h_new, hu * ratio, hv * ratio
