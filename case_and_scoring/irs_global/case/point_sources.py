"""Point sources: a discharge hydrograph Q(t) added to a set of 2D cells (7 Nov 2026, Claude lab_research; lock A27).

Case-side, as case/pumps.py (ADR-0003: no project code in the engine). Applied after each surface step (operator split):
for each source s, the volume V_s = integral of Q_s over [t, t + dt] (Q piecewise linear in time, 0 outside its record;
trapezoid over the step) is spread over its cells as a uniform depth increment V_s / sum(cell area). Momentum is not
changed (the water enters at rest). Volumes are counted per source (point_source_m3) and enter the mass ledger as an
input. Used for the X-JKT January 2013 West Flood Canal (Kanal Banjir Barat) breach at Latuharhary.

File (.npz): cell (int, all source cells), source (int, source index per cell), t_s (T,), q_m3ps (T, ns), names (ns,).
Without --point-sources the runner never imports this module, so runs without it are bit-identical.
"""

from __future__ import annotations

import numpy as np

from floodastra.core.network_kernels import scatter_add_1d


class PointSources:
    def __init__(self, xp, area, cell, source, t_s, q_m3ps, names=None):
        cell = np.asarray(cell, np.int64)
        source = np.asarray(source, np.int64)
        self.t = np.asarray(t_s, np.float64)
        self.q = np.asarray(q_m3ps, np.float64).reshape(self.t.size, -1)
        self.ns = self.q.shape[1]
        if cell.shape != source.shape or source.min() < 0 or source.max() >= self.ns:
            raise ValueError("point sources: cell/source arrays do not match q_m3ps")
        if np.unique(cell).size != cell.size:
            raise ValueError("point sources: a cell belongs to more than one source")
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("point sources: t_s must increase")
        area = np.asarray(area, np.float64)
        tot = np.bincount(source, weights=area[cell], minlength=self.ns)
        if np.any(tot <= 0):
            raise ValueError("point sources: a source has no cell area")
        self.xp, self.n = xp, area.size
        self.dst = xp.array(cell.astype(np.int32))
        self.src = source
        self.inv_tot = 1.0 / tot
        self.volume_m3 = 0.0
        self.source_m3 = np.zeros(self.ns)
        self.info = {"names": [str(x) for x in names] if names is not None else [str(i) for i in range(self.ns)],
                     "cells": [int((source == s).sum()) for s in range(self.ns)], "area_m2": tot.tolist(),
                     "t_range_s": [float(self.t[0]), float(self.t[-1])], "peak_m3ps": self.q.max(axis=0).tolist(),
                     "record_volume_m3": [float(np.trapezoid(self.q[:, s], self.t)) for s in range(self.ns)]}

    def rate(self, t_s):
        return np.array([np.interp(t_s, self.t, self.q[:, s], left=0.0, right=0.0) for s in range(self.ns)])

    def apply(self, h, t_s, dt):
        v = 0.5 * (self.rate(t_s) + self.rate(t_s + dt)) * dt                 # m3 per source this step
        if not np.any(v > 0.0):
            return h
        self.volume_m3 += float(v.sum())
        self.source_m3 += v
        dh_cell = (v * self.inv_tot)[self.src]                               # m per cell
        xp = self.xp
        return h + scatter_add_1d(self.dst, xp.array(dh_cell.astype(np.float32)), self.n)
