"""Discharge (flux-form, momentum-carrying) inflow boundary built on the engine's stage boundary (30 Oct 2026).

Why: the engine's InflowBoundary adds the discharge as a zero-momentum mass source in the boundary cells. With a large Q on a
few channel edges (Houston White Oak: ~1,000-1,350 m3/s on 4 edges) the water has to be pushed out of those cells by a
pressure head: ~+4 m at the White Oak edge (worklog 30 Oct 08:33 IST), which raised the whole upper White Oak.

How (case-side, engine R1.6.1 unchanged): the inflow edges are dirichlet-stage edges with the engine's "riemann" ghost
velocity (triangular_backend.STAGE_BOUNDARY_VELOCITY = "riemann": ghost depth h_b = stage - bed_left, ghost normal velocity
u_b = u_L + 2 (sqrt(g h_L) - sqrt(g h_b)), tangential velocity zero for inflow). Before every step the stage of each inflow
edge is set so that the ghost state carries the target unit discharge q_e inward:
    h_b * (2 sqrt(g h_b) - u_L - 2 sqrt(g h_L)) = q_e           (u_L = interior normal velocity, outward positive)
solved for h_b (bisection, the root above the critical state). The target Q(t) is split over the edges in proportion to
their conveyance K_e = (1/n) h_L^(5/3) L_e (wet interior cells; by edge length when all are dry). The HLL flux through the
ghost state differs from h_b u_b, so the delivered volume (probe on these edges) is fed back: the next targets are scaled by
1 + (V_target - V_delivered) / (Q dt_relax), dt_relax = 120 s, clipped to [0.5, 2]. Water then enters with momentum
(no source), and the ledger counts it as boundary flux; the target and delivered volumes are reported.
"""

from __future__ import annotations

import numpy as np

G = 9.80665


class _Level:
    """Stand-in for TimeSeries in StageBoundary: returns the level last set by DischargeBC."""

    def __init__(self, owner, k):
        self.owner, self.k = owner, k

    def at(self, t_s):
        return float(self.owner.levels[self.k])


class DischargeBC:
    def __init__(self, name, edges, series, topo_host, relax_s=120.0):
        self.name, self.edges, self.series = name, np.asarray(edges, np.int64), series
        L = np.asarray(topo_host.edge_left_cell)
        self.cell = L[self.edges]
        self.bed = np.asarray(topo_host.bed_elevation_m, np.float64)[self.cell]
        self.nx = np.asarray(topo_host.edge_normal_x, np.float64)[self.edges]
        self.ny = np.asarray(topo_host.edge_normal_y, np.float64)[self.edges]
        self.len = np.asarray(topo_host.edge_length_m, np.float64)[self.edges]
        self.n = np.asarray(topo_host.manning_n, np.float64)[self.cell] if np.ndim(topo_host.manning_n) else np.full(self.edges.size, float(topo_host.manning_n))
        self.levels = self.bed.copy()
        self.relax = relax_s
        self.v_target = 0.0
        self.v_delivered = 0.0
        self.scale = 1.0
        self._dev = None

    def stage_boundaries(self):
        from floodastra.forcing import StageBoundary
        return [StageBoundary(np.array([e]), _Level(self, k), f"{self.name}_{k}") for k, e in enumerate(self.edges)]

    def update(self, state, t, dt, xp):
        """Set the edge levels for the step [t, t + dt] from the interior state (one small device -> host copy)."""
        if self._dev is None or self._dev[0] is not xp:
            self._dev = (xp, xp.array(self.cell.astype(np.int32)))
        idx = self._dev[1]
        h = np.asarray(xp.take(state.h_m, idx), np.float64)
        hu = np.asarray(xp.take(state.hu_m2ps, idx), np.float64)
        hv = np.asarray(xp.take(state.hv_m2ps, idx), np.float64)
        Q = max(self.series.integral(t, t + dt) / dt, 0.0)
        wet = h > 1e-3
        w = np.where(wet, (1.0 / self.n) * np.maximum(h, 0) ** (5 / 3) * self.len, 0.0)
        if w.sum() <= 0:
            w = self.len.copy()
        q = Q * self.scale * w / w.sum() / self.len                    # target unit discharge inward (m2/s)
        uL = np.where(wet, (hu * self.nx + hv * self.ny) / np.maximum(h, 1e-3), 0.0)
        cL = np.sqrt(G * np.maximum(h, 0))
        a = uL + 2 * cL
        # f(hb) = hb (2 sqrt(g hb) - a) - q ; root above the minimum of f (at sqrt(g hb) = a / 3)
        hmin = np.maximum(a, 0) ** 2 / (9 * G)
        lo, hi = hmin, np.maximum(hmin, 1e-3) + 50.0
        f = lambda hb: hb * (2 * np.sqrt(G * hb) - a) - q             # noqa: E731
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            pos = f(mid) > 0
            hi = np.where(pos, mid, hi)
            lo = np.where(pos, lo, mid)
        hb = np.where(q > 0, 0.5 * (lo + hi), 0.0)
        self.levels = self.bed + hb
        self.v_target += Q * dt
        return Q

    def feedback(self, delivered_m3, Q, dt):
        """delivered_m3: volume that entered through these edges in the step (positive inward)."""
        self.v_delivered += delivered_m3
        if Q > 0:
            err = self.v_target - self.v_delivered
            self.scale = float(np.clip(1.0 + err / (Q * self.relax), 0.5, 2.0))

    def info(self):
        return {"name": self.name, "edges": int(self.edges.size), "width_m": float(self.len.sum()),
                "target_m3": self.v_target, "delivered_m3": self.v_delivered,
                "delivered_rel_err": (self.v_delivered - self.v_target) / max(self.v_target, 1e-9), "scale_last": self.scale}
