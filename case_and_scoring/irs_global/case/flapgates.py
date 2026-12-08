"""One-way flap-gated outlets through the S2/S3 walls (2D land cell -> 2D channel cell).

Default wall rule since 2026-10-26 (Udit); plain walls without outlets are kept as a sensitivity (_EXP-nogate). The engine's FLAP_GATE discharge law (floodastra.physics.structures,
used unchanged) is applied case-side to one outlet per wall edge, after each surface step (operator split, as the
Gurugram leg exchange): up = land cell, dn = channel cell, sill = max(bed land, bed channel), opening x width =
OPENING_M x WIDTH_M, Cd = CD. Flow only land -> channel, only while the land water level exceeds the channel level.
Volumes are donor-limited (land water shared among the outlets of a land cell) and capped at the volume that would
equalise the two levels, so mass is conserved exactly; the land cell's momentum is scaled with its depth.
"""

from __future__ import annotations

import numpy as np

from floodastra.core.network_kernels import scatter_add_1d
from floodastra.physics import structures as st

OPENING_M, WIDTH_M, CD = 0.6, 0.6, 0.6     # one 600 mm x 600 mm flap-gated outlet per 30 m wall edge


class FlapGates:
    def __init__(self, case, xp, outlet: dict | None = None):
        o = outlet or {}
        opening, width, cd = o.get("opening_m", OPENING_M), o.get("width_m", WIDTH_M), o.get("cd", CD)
        t = case.topology_host
        L = np.asarray(t.edge_left_cell)[case.wall_edges]
        R = np.asarray(t.edge_right_cell)[case.wall_edges]
        self.chan = np.where(case.wall_sign > 0, L, R).astype(np.int32)
        self.land = np.where(case.wall_sign > 0, R, L).astype(np.int32)
        bed = np.asarray(t.bed_elevation_m, np.float64)
        area = case.cell_area
        n = area.size
        share = np.bincount(self.land, minlength=n)[self.land].astype(np.float64)   # outlets per land cell
        k = self.land.size
        s = st.Structures(np.arange(k), np.full(k, st.FLAP_GATE), np.maximum(bed[self.land], bed[self.chan]),
                          np.full(k, width), np.full(k, cd), np.full(k, opening), np.zeros(k))
        self.sa = st.to_arrays(s, xp)
        f = lambda a: xp.array(np.asarray(a, np.float32))   # noqa: E731
        self.xp, self.n = xp, n
        self.il, self.ic = xp.array(self.land), xp.array(self.chan)
        self.bl, self.bc = f(bed[self.land]), f(bed[self.chan])
        self.al, self.ac = f(area[self.land]), f(area[self.chan])
        self.inv_area = f(1.0 / area)
        self.share = f(share)
        self.eq = f(area[self.land] * area[self.chan] / (area[self.land] + area[self.chan]))
        self.volume_m3 = 0.0
        self.info = {"outlets": int(k), "opening_m": opening, "width_m": width, "cd": cd,
                     "rule": __doc__.split("\n\n")[1].replace("\n", " ")}

    def apply(self, h, hu, hv, dt):
        xp = self.xp
        hl, hc = h[self.il], h[self.ic]
        up, dn = self.bl + hl, self.bc + hc
        q = st.structure_discharge(xp, self.sa, up, dn)                       # >= 0 (one way)
        v = xp.minimum(q * dt, hl * self.al / self.share)
        v = xp.minimum(v, xp.maximum(up - dn, 0.0) * self.eq / self.share)
        dh = scatter_add_1d(self.ic, v, self.n) - scatter_add_1d(self.il, v, self.n)
        h_new = xp.maximum(h + dh * self.inv_area, 0.0)
        ratio = xp.where(h > 1e-6, h_new / xp.maximum(h, 1e-6), 0.0)
        ratio = xp.minimum(ratio, 1.0)
        self.volume_m3 = self.volume_m3 + xp.sum(v)
        return h_new, hu * ratio, hv * ratio
